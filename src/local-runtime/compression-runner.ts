import { randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { quantizeModel } from "./quantize.js";
import { dirname, isAbsolute, join, resolve } from "node:path";
import { z } from "zod";
import { ensureBenchmarkDatasets } from "./benchmark-datasets.js";
import { offlineExportEnvironment } from "./huggingface-cache.js";
import { parseLocalRunnerConfig } from "./orchestrator.js";
import { prefetchBaseModel } from "./prefetch.js";
import { buildBundledPythonCommand, runLoggedProcess, withBundledPythonEnvironment } from "./process-runner.js";
import type { CompressionProject } from "./project-workflow.js";

const score = z.object({
  accuracy_pct: z.number(), retained_pct: z.number(), pilot_pass: z.boolean(),
  correct: z.number().int(), total: z.number().int(),
}).passthrough();

export async function runCompressionPipeline(
  project: CompressionProject,
  output?: string,
  progress?: (line: string) => void,
) {
  const { document, source, spec } = project;
  const gguf = document.quantization === "q4_k_m";
  const llama = process.env.TT_LLAMA_CPP;
  if (gguf && (process.platform !== "linux" || !llama || !isAbsolute(llama)
    || !["llama-quantize", "llama-completion", "llama-server"].every(name => existsSync(join(llama, "build/bin", name))))) {
    throw new Error("The Muse GGUF recipe requires Linux and TT_LLAMA_CPP pointing to a trusted llama.cpp checkout with llama-quantize, llama-completion and llama-server built in build/bin.");
  }
  const root = resolve(output ?? join(".tuned-tensor", "compression-runs", randomUUID()));
  await mkdir(dirname(root), { recursive: true });
  await mkdir(root, { mode: 0o700 });
  await writeFile(join(root, "tunedtensor.json"), source, { flag: "wx" });
  const env = withBundledPythonEnvironment(offlineExportEnvironment());
  env.OMP_NUM_THREADS ??= "4";
  if (document.base_model === "meta-models/Muse-Glimmer-1.5-30B") env.PYTORCH_CUDA_ALLOC_CONF ??= "expandable_segments:True";
  const check = buildBundledPythonCommand("-c", [
    "import torch, sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 1)",
  ]);
  progress?.("Checking local CUDA and BF16 support");
  const checkLog = join(root, "preflight.log");
  const hardware = await runLoggedProcess({
    command: check.command, commandArgs: check.commandArgs, env, logPath: checkLog, stage: "preflight",
  });
  if (hardware.exitCode !== 0) {
    throw new Error(`Compression requires a local BF16-capable CUDA GPU and TT's locked runtime. See ${checkLog}.`);
  }
  const offline = /^(1|true|yes|on)$/i.test(process.env.HF_HUB_OFFLINE ?? "");
  progress?.(`Verifying ${document.base_model} at ${document.revision}`);
  const model = await prefetchBaseModel({
    source: { repo: document.base_model, revision: document.revision },
    config: parseLocalRunnerConfig({ artifactRoot: root }),
    localOnly: offline,
  });
  if (!model.snapshot_path || model.snapshot_revision !== document.revision) {
    throw new Error("Expected a verified checkpoint matching the compression spec.");
  }
  const { benchmarksDir } = await ensureBenchmarkDatasets({
    suites: document.evaluation.suites,
    calibration: !!document.distillation,
    autoDownload: !offline, onProgress: progress,
  });
  if (gguf) {
    progress?.("Exporting a standalone Q4_K_M GGUF with llama.cpp");
    await quantizeModel(model.snapshot_path, { output: join(root, "student"), format: "q4_k_m" });
    env.TT_LLAMA_CPP = llama;
  }
  const cmd = buildBundledPythonCommand("compress.py", [
    ...(document.evaluation.generated ? ["--muse-512", ...(offline ? [] : ["--fetch-eval"])] : []),
    "--base", model.snapshot_path, "--benchmarks-dir", benchmarksDir, "--output", root,
  ]);
  const logPath = join(root, "compression.log");
  const result = await runLoggedProcess({
    command: cmd.command, commandArgs: cmd.commandArgs, env, logPath, stage: "compression",
    onLine: (line, stream) => { if (stream === "stdout") progress?.(line); },
  });
  if (result.exitCode !== 0) {
    const tail = (await readFile(logPath, "utf8")).trim().split("\n").slice(-5).join("\n");
    throw new Error(`Compression failed. See ${logPath}\n${tail}`);
  }
  const report_path = join(root, "report.json");
  const variant = score.extend({ total: z.literal(8 * document.evaluation.examples_per_suite) });
  const generatedScore = score.omit({ pilot_pass: true }).extend({ total: z.literal(512) });
  const report = z.object({
    generated: z.object({
      combined: z.object({ bf16: generatedScore, packed: generatedScore,
        distilled: document.distillation ? generatedScore : z.never().optional() }),
    }).passthrough().optional(),
    combined: z.object({ bf16: variant, packed: variant, distilled: document.distillation ? variant : z.never().optional() }),
    training: z.object({ teacher_bytes: z.number(), packed_bytes: z.number(), correction_bytes: z.number().optional(), bundle_bytes: z.number().optional() }),
  }).parse(JSON.parse(await readFile(report_path, "utf8")));
  if (!!document.evaluation.generated !== !!report.generated) {
    throw new Error("Generated results do not match the requested evaluation.");
  }
  return { spec, report_path, model_dir: join(root, "student"), ...report };
}
