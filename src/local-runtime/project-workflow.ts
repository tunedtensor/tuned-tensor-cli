import { compressionSpecSchema, isCompressionSpec } from "./compression-spec.js";
import { localRuntimePackageRoot } from "./package-root.js";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { createRunPlan, pipelineForRunInput } from "../pipeline.js";
import { parseLocalRunInput, specHash, loadLocalRunInput, type LocalRunInput } from "./local-project.js";
import { parseLocalRunnerConfig } from "./orchestrator.js";
import type { LocalBehaviorSpecFile, LocalRunnerConfig } from "./contracts.js";
import { DEFAULT_PROJECT_STORE_ROOT, expandUserPath } from "../paths.js";

export function configForSpec(spec: LocalBehaviorSpecFile, specPath: string): LocalRunnerConfig {
  return parseLocalRunnerConfig({
    storeRoot: process.env.TT_LOCAL_HOME?.trim() ? expandUserPath(process.env.TT_LOCAL_HOME.trim()) : DEFAULT_PROJECT_STORE_ROOT,
    ...spec.runtime,
    ...(spec.evaluation ? { evaluation: spec.evaluation } : {}),
  }, specPath);
}

/** Direct downloads can run before a valid adapter spec exists. */
export async function resolveDownloadConfig(specPath: string, configPath?: string, warn?: (message: string) => void): Promise<LocalRunnerConfig> {
  let input: LocalRunInput | undefined;
  try {
    if (existsSync(specPath)) input = await loadLocalRunInput(specPath);
  } catch (error) {
    // Invalid documents cannot contribute settings, but I/O failures should remain visible.
    if ((error as NodeJS.ErrnoException).code) throw error;
  }
  if (input?.kind === "spec") return (await resolveProjectConfig(specPath, configPath, warn, input)).config;
  return configPath
    ? parseLocalRunnerConfig(JSON.parse(await readFile(configPath, "utf8")), resolve(configPath))
    : parseLocalRunnerConfig({});
}

export async function resolveProjectConfig(specPath: string, configPath?: string, warn?: (message: string) => void, loaded?: LocalRunInput): Promise<{ config: LocalRunnerConfig; legacyConfigPath?: string }> {
  const input = loaded ?? (existsSync(specPath) ? await loadLocalRunInput(specPath) : undefined);
  const legacy = await readLegacyConfig(specPath, configPath, input);
  return configuration(input, specPath, legacy, warn);
}

type LegacyConfig = { path: string; source: Buffer };

export function localConfigPath(explicitPath: string | undefined, specPath: string): string | undefined {
  if (explicitPath) return resolve(explicitPath);
  const adjacent = join(dirname(resolve(specPath)), "local-runner.json");
  return existsSync(adjacent) ? adjacent : undefined;
}

async function readLegacyConfig(path: string, explicit?: string, input?: LocalRunInput): Promise<LegacyConfig | undefined> {
  // Sealed approval snapshots already contain the reviewed configuration.
  if (!explicit && input && input.kind !== "request" && input.spec.runtime && /^\..+\.tt-agent-[0-9a-f-]+\.json$/.test(basename(path))) return;
  const candidate = localConfigPath(explicit, path);
  if (candidate) return { path: candidate, source: await readFile(candidate) };
}

function configuration(input: LocalRunInput | undefined, path: string, legacy?: LegacyConfig, warn?: (message: string) => void) {
  const spec = input && input.kind !== "request" ? input.spec : undefined;
  if (!legacy) return { config: spec ? configForSpec(spec, path) : parseLocalRunnerConfig({}) };
  if (spec?.runtime || spec?.evaluation) {
    throw new Error("Conflicting configuration sources: tunedtensor.json contains runtime/evaluation settings and a legacy runner config is present. Migrate to tunedtensor.json; do not silently override the spec.");
  }
  const config = parseLocalRunnerConfig(JSON.parse(legacy.source.toString("utf8")), legacy.path);
  warn?.("Legacy local-runner.json detected; migrate its settings into tunedtensor.json with tt pipeline migrate.");
  return { config, legacyConfigPath: legacy.path };
}

interface ProjectOptions {
  requested?: unknown;
  selection?: Parameters<typeof createRunPlan>[2];
  allowRequest?: boolean;
}

/** Resolve exactly the bytes supplied by the caller. Chat supplies workspace-checked files. */
export async function resolveProject(path: string, source: Buffer, options: ProjectOptions & {
  legacy: (input: LocalRunInput) => Promise<LegacyConfig | undefined>;
  warn?: (message: string) => void;
}) {
  const input = parseLocalRunInput(JSON.parse(source.toString("utf8")), path);
  if (input.kind === "request" && !options.allowRequest) {
    throw new Error(`TT expects a tunedtensor.json behavior spec, not a full run request: ${path}`);
  }
  const { config, legacyConfigPath } = configuration(input, path, await options.legacy(input), options.warn);
  const document = pipelineForRunInput(input, options.requested);
  const plan = projectPlan(input, document, config, options.selection);
  const engine = input.kind === "foundation-spec" ? "foundation" : input.kind === "decision-spec" ? "decision" : "adapter";
  const spec = { path, sha256: specHash(source), engine } as const;
  return { input, spec, document, plan, config, legacyConfigPath };
}

export function projectPlan(input: LocalRunInput | undefined, document: unknown, config: LocalRunnerConfig, selection?: ProjectOptions["selection"]) {
  const plan = createRunPlan(input, document, selection);
  if (config.gpu && plan.adapter_rl) throw new Error("Adapter RL supports local CUDA only.");
  if (config.gpu && plan.adapter_abliteration) throw new Error("Adapter abliteration supports local CUDA only.");
  if (!config.gpu) return plan;
  const { provider, instanceId, region, profile } = config.gpu;
  return { ...plan, gpu: { provider, instanceId, region, profile } };
}

export async function loadProject(path: string, options: ProjectOptions & { config?: string; warn?: (message: string) => void } = {}) {
  const source = await readFile(path);
  return resolveProject(path, source, { ...options, legacy: input => readLegacyConfig(path, options.config, input) });
}

const compressionExamples = new Map([
  ["builtin:qwen35-4b-int4", "tunedtensor.json"],
  ["builtin:muse15-30b-gguf", "muse-glimmer-1.5-gguf/tunedtensor.json"],
  ["builtin:muse15-30b-int4", "muse-glimmer-1.5/tunedtensor.json"],

]);

// Resolve a local file or an immutable spec shipped in the package.
export function foregroundSpecPath(spec: string): string {
  const example = compressionExamples.get(spec);
  return example
    ? join(localRuntimePackageRoot(import.meta.url), "examples/single-spec/compression", example)
    : resolve(spec);
}

export async function loadForegroundProject(path: string, options: ProjectOptions & {
  config?: string; warn?: (message: string) => void; resume?: string;
} = {}) {
  const source = await readFile(path);
  const raw: unknown = JSON.parse(source.toString("utf8"));
  if (!isCompressionSpec(raw)) {
    return resolveProject(path, source, { ...options, legacy: input => readLegacyConfig(path, options.config, input) });
  }
  const document = compressionSpecSchema.parse(raw);
  if (options.requested !== undefined || options.resume || options.selection?.only || options.selection?.skip
      || localConfigPath(options.config, path)) {
    throw new Error("Compression runs the full local spec. Separate recipes, runner configs, resume and step selection are unsupported.");
  }
  const spec = { path, sha256: specHash(source), engine: document.engine };
  const steps = ["prefetch", "quantize", ...(document.distillation ? ["distill"] : []), "benchmark", "compare"]
    .map(id => ({ id, uses: id, target: "local", transfers: [] }));
  const plan = { ...document, spec, steps };
  return { compression: true as const, plan, document, source, spec };
}

export type CompressionProject = Extract<Awaited<ReturnType<typeof loadForegroundProject>>, { compression: true }>;
