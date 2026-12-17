import { lstat, mkdir, mkdtemp, readdir, readFile, realpath, rename, rm, writeFile } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { bundleLayout, bundleManifest, inspectBundle, type BundleLayout } from "./model-bundle.js";

export interface QuantizationOptions {
  output?: string;
  format?: string;
  base?: string;
  tokenizer?: string;
  checkHoldout?: boolean;
}

interface Source {
  readonly directory: string;
  readonly files: ReadonlySet<string>;
  readonly config?: Record<string, unknown>;
}

export interface QuantizationPlan {
  readonly kind: string;
  /** Write a standalone bundle and reject if reloading or probing it fails. */
  exportAndVerify(bundle: string): Promise<{
    source_bytes: number;
    holdout?: {
      checkpoint_verified: boolean;
      count: number;
      changed: number;
      original: { accuracy: number; macro_f1: number };
      quantized: { accuracy: number; macro_f1: number };
    };
  }>;
}

/** Only trusted code registered at build time can handle a format. */
export interface QuantizationBackend {
  readonly id: string;
  readonly layouts: readonly BundleLayout[];
  /** Omit for an implementation that requires an explicit --format. */
  readonly defaultFormat?: string;
  matches(source: Source): boolean;
  /** Explain a misplaced input when listing formats alone would be misleading. */
  inputHint?(source: Source): string | undefined;
  prepare(source: Source, options: Omit<QuantizationOptions, "output"> & { format: string }): Promise<QuantizationPlan>;
}

async function requireAbsent(path: string) {
  const info = await lstat(path).catch(error => {
    if (error.code !== "ENOENT") throw error;
  });
  if (info) throw new Error("Choose a new --output directory. Refusing to overwrite " + path);
}

function formats(backend: QuantizationBackend) {
  return [...new Set(backend.layouts.flatMap(layout => layout.formats))];
}

function select(backends: readonly QuantizationBackend[], source: Source, requested?: string) {
  const matches = backends.filter(b => b.matches(source));
  if (!matches.length) throw new Error("Unrecognized model directory for quantization.");
  const format = requested?.toLowerCase();
  const candidates = matches.filter(b => format === undefined ? b.defaultFormat !== undefined : formats(b).includes(format));
  if (!candidates.length) {
    const hint = matches.length === 1 && matches[0]!.inputHint?.(source);
    if (hint) throw new Error(hint);
    const available = new Set(matches.flatMap(formats));
    throw new Error("Choose a supported --format for this model: " + [...available].join(", ") + ".");
  }
  if (candidates.length > 1) {
    throw new Error("Ambiguous quantization backend: " + candidates.map(b => b.id).join(", ") + ".");
  }
  const backend = candidates[0]!;
  return { backend, format: format ?? backend.defaultFormat! };
}

/** Stage beside the destination so publication is a single rename. */
async function publish(backend: QuantizationBackend, plan: QuantizationPlan, output: string, format: string, checkHoldout: boolean) {
  const layout = bundleLayout(backend.layouts, plan.kind, format);
  const { kind, file } = layout;
  const stage = await mkdtemp(join(dirname(output), ".tt-quantize-"));
  try {
    const bundle = join(stage, "bundle");
    await mkdir(bundle, { mode: 0o700 });
    const { source_bytes, holdout } = await plan.exportAndVerify(bundle);
    if (checkHoldout && !holdout) throw new Error("Missing requested holdout results.");
    const hashes = await inspectBundle(bundle, layout, false);
    if (!Number.isSafeInteger(source_bytes) || source_bytes <= hashes.model_bytes) {
      throw new Error("Export did not reduce weight size.");
    }
    const report = {
      schema_version: 1, backend: backend.id, kind, format, file, source_bytes, ...hashes,
      ...(holdout && { holdout }),
      reduction_percent: Math.round(1000 * (1 - hashes.model_bytes / source_bytes)) / 10,
    };
    await writeFile(join(bundle, bundleManifest), JSON.stringify(report, null, 2) + "\n", { mode: 0o600, flag: "wx" });
    await requireAbsent(output);
    await rename(bundle, output);
    return { output, ...report };
  } finally {
    await rm(stage, { recursive: true, force: true });
  }
}

export function createQuantizer(backends: readonly QuantizationBackend[]) {
  const registry = [...backends];
  const ids = registry.map(b => b.id);
  if (ids.some(id => !id.trim()) || new Set(ids).size !== ids.length) {
    throw new Error("Quantization backend IDs must be unique and nonempty.");
  }
  for (const backend of registry) {
    const { id, layouts, defaultFormat } = backend;
    if (!layouts.length || layouts.some(({ formats }) =>
      !formats.length || formats.some(f => !f || f !== f.trim().toLowerCase()) ||
      new Set(formats).size !== formats.length) ||
      (defaultFormat !== undefined && !formats(backend).includes(defaultFormat))) {
      throw new Error("Invalid quantization formats for " + id + ".");
    }
  }

  async function resolveBackend(input: string, requested?: string) {
    const directory = await realpath(input);
    const files = new Set(await readdir(directory));
    const config = files.has("config.json") ? JSON.parse(await readFile(join(directory, "config.json"), "utf8")) : undefined;
    const source = { directory, files, config };
    return { source, ...select(registry, source, requested) };
  }

  async function quantizeModel(input: string, { output: target, format: requested, ...options }: QuantizationOptions) {
    if (!target) throw new Error("Provide --output with a new directory.");
    const { source, backend, format } = await resolveBackend(input, requested);
    const output = join(await realpath(dirname(resolve(target))), basename(resolve(target)));
    await requireAbsent(output);
    if (options.base) options.base = await realpath(options.base);
    for (const dir of [source.directory, ...(options.base ? [options.base] : [])]) {
      const path = relative(dir, output);
      if (!isAbsolute(path) && !path.startsWith(".." + sep)) throw new Error("Choose an output outside the source directories.");
    }
    const plan = await backend.prepare(source, { ...options, format });
    if (process.stderr.isTTY) console.error(`Exporting ${format} locally and checking inference${options.checkHoldout ? " on the frozen holdout" : ""}…`);
    return publish(backend, plan, output, format, !!options.checkHoldout);
  }

  return Object.assign(quantizeModel, {
    async resolve(input: string, requested?: string) {
      const { backend, format } = await resolveBackend(input, requested);
      return { backend: backend.id, format };
    },
  });
}
