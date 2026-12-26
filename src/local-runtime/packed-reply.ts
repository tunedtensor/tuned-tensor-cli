import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { z } from "zod";
import { offlineExportEnvironment } from "./huggingface-cache.js";
import { buildBundledPythonCommand, withBundledPythonEnvironment } from "./process-runner.js";

const replySchema = z.object({
  text: z.string(),
  format: z.literal("tt-muse15-int4-v1"),
  model_tensor_bytes: z.number().int().positive(),
  peak_torch_cuda_bytes: z.number().int().positive(),
});

export async function packedReply(directory: string, prompt?: string, maxTokens = 128) {
  if (!prompt?.trim()) throw new Error("Provide --prompt with a question.");
  if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 4096) {
    throw new Error("--max-tokens must be an integer between 1 and 4096.");
  }
  const folder = resolve(directory);
  const manifest = JSON.parse(await readFile(join(folder, "packed.json"), "utf8"));
  if (manifest?.format !== "tt-muse15-int4-v1") {
    throw new Error("Expected a TT Muse Glimmer 1.5 INT4 directory.");
  }
  const { command, commandArgs } = buildBundledPythonCommand("muse_reply.py", [folder, String(maxTokens)]);
  const env = withBundledPythonEnvironment(offlineExportEnvironment());
  env.PYTORCH_CUDA_ALLOC_CONF ??= "expandable_segments:True";
  const stdout = await new Promise<string>((accept, reject) => {
    const child = execFile(command, commandArgs, { env, encoding: "utf8" }, (error, output, stderr) => {
      if (error) reject(new Error(stderr.trim().split("\n").slice(-4).join("\n") || error.message));
      else accept(output);
    });
    child.stdin?.on("error", reject);
    child.stdin?.end(prompt);
  });
  return replySchema.parse(JSON.parse(stdout));
}
