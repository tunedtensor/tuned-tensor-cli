import { lstat, mkdir, mkdtemp, readdir, readFile, realpath, rename, rm, writeFile } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { sha256File } from "./audit.js";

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
  readonly file: string;
  /** Write a standalone bundle and reject if reloading or probing it fails. */
  exportAndVerify(bundle: string): Promise<{
    source_bytes: number;
    support_sha256?: Record<string, string>;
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
  readonly formats: readonly string[];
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

function select(backends: readonly QuantizationBackend[], source: Source, requested?: string) {
  const matches = backends.filter(b => b.matches(source));
  if (!matches.length) throw new Error("Unrecognized model directory for quantization.");
  const format = requested?.toLowerCase();
  const candidates = matches.filter(b => format === undefined ? b.defaultFormat !== undefined : b.formats.includes(format));
  if (!candidates.length) {
    const hint = matches.length === 1 && matches[0]!.inputHint?.(source);
    if (hint) throw new Error(hint);
    const formats = new Set(matches.flatMap(b => b.formats));
    throw new Error("Choose a supported --format for this model: " + [...formats].join(", ") + ".");
  }
  if (candidates.length > 1) {
    throw new Error("Ambiguous quantization backend: " + candidates.map(b => b.id).join(", ") + ".");
  }
  const backend = candidates[0]!;
  return { backend, format: format ?? backend.defaultFormat! };
}

/** Stage beside the destination so publication is a single rename. */
async function publish(plan: QuantizationPlan, output: string, format: string, checkHoldout: boolean) {
  const { kind, file } = plan;
  if (!kind.trim() || !/^[\w-][\w.-]*$/.test(file) || file.toLowerCase() === "quantization.json") {
    throw new Error("Invalid quantization export plan for " + format + ".");
  }
  const stage = await mkdtemp(join(dirname(output), ".tt-quantize-"));
  try {
    const bundle = join(stage, "bundle");
    await mkdir(bundle, { mode: 0o700 });
    const { source_bytes, support_sha256, holdout } = await plan.exportAndVerify(bundle);
    if (checkHoldout && !holdout) throw new Error("Missing requested holdout results.");
    const path = join(bundle, file);
    const model = await lstat(path);
    if (!model.isFile()) throw new Error("Expected a regular quantized model file.");
    if (!Number.isSafeInteger(source_bytes) || !model.size || source_bytes <= model.size) {
      throw new Error("Export did not reduce weight size.");
    }
    const report = {
      kind, format, file, sha256: await sha256File(path), source_bytes,
      ...(support_sha256 && { support_sha256 }), ...(holdout && { holdout }),
      model_bytes: model.size, reduction_percent: Math.round(1000 * (1 - model.size / source_bytes)) / 10,
    };
    await writeFile(join(bundle, "quantization.json"), JSON.stringify(report, null, 2) + "\n", { mode: 0o600, flag: "wx" });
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
  for (const { id, formats, defaultFormat } of registry) {
    if (!formats.length || formats.some(f => !f || f !== f.trim().toLowerCase()) ||
        new Set(formats).size !== formats.length || (defaultFormat !== undefined && !formats.includes(defaultFormat))) {
      throw new Error("Invalid quantization formats for " + id + ".");
    }
  }

  return async function quantizeModel(input: string, { output: target, format: requested, ...options }: QuantizationOptions) {
    if (!target) throw new Error("Provide --output with a new directory.");
    const directory = await realpath(input);
    const output = join(await realpath(dirname(resolve(target))), basename(resolve(target)));
    await requireAbsent(output);
    if (options.base) options.base = await realpath(options.base);
    for (const dir of [directory, ...(options.base ? [options.base] : [])]) {
      const path = relative(dir, output);
      if (!isAbsolute(path) && !path.startsWith(".." + sep)) throw new Error("Choose an output outside the source directories.");
    }
    const files = new Set(await readdir(directory));
    const config = files.has("config.json") ? JSON.parse(await readFile(join(directory, "config.json"), "utf8")) : undefined;
    const source = { directory, files, config };
    const { backend, format } = select(registry, source, requested);
    const plan = await backend.prepare(source, { ...options, format });
    if (process.stderr.isTTY) console.error(`Exporting ${format} locally and checking inference${options.checkHoldout ? " on the frozen holdout" : ""}…`);
    return publish(plan, output, format, !!options.checkHoldout);
  };
}
