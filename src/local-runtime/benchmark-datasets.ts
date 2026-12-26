import { mkdir, stat } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { defaultBenchmarksDir } from "../paths.js";
import { writeFileAtomic } from "./artifacts.js";

export interface BuiltinBenchmarkSource {
  id: string;
  relativePath: string;
  repo: string;
  config: string;
  split: string;
}

const SUITE_ALIASES: Record<string, readonly string[]> = {
  tiny: ["tiny_mmlu", "tiny_arc", "tiny_winogrande", "tiny_hellaswag"],
  finance: ["finance_phrasebank", "finance_mmlu_econ"],
  commonsense: ["arc_challenge", "winogrande", "hellaswag"],
  all: [
    "finance_phrasebank",
    "finance_mmlu_econ",
    "arc_challenge",
    "winogrande",
    "hellaswag",
  ],
};

const MMLU_SOURCE: BuiltinBenchmarkSource = {
  id: "mmlu",
  relativePath: "mmlu/test.jsonl",
  repo: "cais/mmlu",
  config: "all",
  split: "test",
};

const ARC_SOURCE: BuiltinBenchmarkSource = {
  id: "arc_challenge",
  relativePath: "arc_challenge/test.jsonl",
  repo: "allenai/ai2_arc",
  config: "ARC-Challenge",
  split: "test",
};

const WINOGRANDE_SOURCE: BuiltinBenchmarkSource = {
  id: "winogrande",
  relativePath: "winogrande/validation.jsonl",
  repo: "allenai/winogrande",
  config: "winogrande_xl",
  split: "validation",
};

const HELLASWAG_SOURCE: BuiltinBenchmarkSource = {
  id: "hellaswag",
  relativePath: "hellaswag/validation.jsonl",
  repo: "Rowan/hellaswag",
  config: "default",
  split: "validation",
};

const FINANCE_PHRASEBANK_SOURCE: BuiltinBenchmarkSource = {
  id: "finance_phrasebank",
  relativePath: "fin_phrasebank_2/data.jsonl",
  repo: "warwickai/financial_phrasebank_mirror",
  config: "default",
  split: "train",
};

export const BUILTIN_BENCHMARK_SOURCES: Record<string, BuiltinBenchmarkSource> = {
  mmlu: MMLU_SOURCE,
  tiny_mmlu: MMLU_SOURCE,
  finance_mmlu_econ: MMLU_SOURCE,
  arc_challenge: ARC_SOURCE,
  tiny_arc: ARC_SOURCE,
  winogrande: WINOGRANDE_SOURCE,
  tiny_winogrande: WINOGRANDE_SOURCE,
  hellaswag: HELLASWAG_SOURCE,
  tiny_hellaswag: HELLASWAG_SOURCE,
  finance_phrasebank: FINANCE_PHRASEBANK_SOURCE,
};

export function expandBenchmarkSuites(rawSuites: readonly string[]): string[] {
  const expanded: string[] = [];
  for (const entry of rawSuites) {
    for (const token of entry.split(",")) {
      const name = token.trim();
      if (!name) continue;
      const targets = SUITE_ALIASES[name.toLowerCase()] ?? [name];
      for (const target of targets) {
        if (!expanded.includes(target)) expanded.push(target);
      }
    }
  }
  return expanded;
}

async function fileNonEmpty(path: string): Promise<boolean> {
  try {
    const info = await stat(path);
    return info.isFile() && info.size > 0;
  } catch {
    return false;
  }
}

function serializeJsonlRow(row: Record<string, unknown>): string {
  return JSON.stringify(row, (_, value) => (typeof value === "bigint" ? Number(value) : value));
}

function hfHeaders(env: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const token = env.HF_TOKEN?.trim() || env.HUGGING_FACE_HUB_TOKEN?.trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function fetchParquetShardUrls(
  source: BuiltinBenchmarkSource,
  fetchImpl: typeof fetch,
  headers: Record<string, string>,
): Promise<string[]> {
  const apiUrl = `https://huggingface.co/api/datasets/${source.repo}/parquet/${encodeURIComponent(source.config)}/${encodeURIComponent(source.split)}`;
  const response = await fetchImpl(apiUrl, { headers });
  if (!response.ok) {
    throw new Error(
      `Failed to resolve Hugging Face Parquet files for ${source.id} (${source.repo}): HTTP ${response.status} ${response.statusText}`,
    );
  }
  const urls = await response.json() as unknown;
  if (!Array.isArray(urls) || urls.length === 0 || !urls.every((item): item is string => typeof item === "string")) {
    throw new Error(`Unexpected Parquet index response for ${source.id} (${source.repo}).`);
  }
  return urls;
}

async function downloadParquetToJsonl(
  source: BuiltinBenchmarkSource,
  targetPath: string,
  fetchImpl: typeof fetch,
  headers: Record<string, string>,
): Promise<number> {
  const shardUrls = await fetchParquetShardUrls(source, fetchImpl, headers);
  const lines: string[] = [];
  for (const url of shardUrls) {
    const response = await fetchImpl(url, { headers });
    if (!response.ok) {
      throw new Error(
        `Failed to download benchmark shard for ${source.id} (${url}): HTTP ${response.status} ${response.statusText}`,
      );
    }
    const buffer = await response.arrayBuffer();
    const rows = await parquetReadObjects({ file: buffer, compressors });
    for (const row of rows) {
      lines.push(serializeJsonlRow(row));
    }
  }
  if (lines.length === 0) {
    throw new Error(`Downloaded benchmark dataset ${source.id} (${source.repo}) contained 0 rows.`);
  }
  await mkdir(dirname(targetPath), { recursive: true });
  await writeFileAtomic(targetPath, `${lines.join("\n")}\n`);
  return lines.length;
}

export interface EnsureBenchmarkDatasetsOptions {
  suites: readonly string[];
  benchmarksDir?: string;
  cwd?: string;
  autoDownload?: boolean;
  /** Compression calibration data is separate from the scored suites. */
  calibration?: boolean;
  env?: NodeJS.ProcessEnv;
  fetchImpl?: typeof fetch;
  onProgress?: (message: string) => void;
}

export interface EnsureBenchmarkDatasetsResult {
  benchmarksDir: string;
  downloaded: string[];
  cached: string[];
}

/**
 * Resolve the benchmark dataset directory (defaulting to ~/.tuned-tensor/benchmarks)
 * and ensure all required built-in suite JSONL files are cached locally.
 */
export async function ensureBenchmarkDatasets(
  options: EnsureBenchmarkDatasetsOptions,
): Promise<EnsureBenchmarkDatasetsResult> {
  const env = options.env ?? process.env;
  const cwd = options.cwd ?? process.cwd();
  const benchmarksDir = options.benchmarksDir
    ? resolve(cwd, options.benchmarksDir)
    : defaultBenchmarksDir(env);
  const autoDownload = options.autoDownload ?? true;
  const fetchImpl = options.fetchImpl ?? fetch;

  const suites = expandBenchmarkSuites(options.suites);
  const requiredSources = new Map<string, BuiltinBenchmarkSource>();
  for (const suite of suites) {
    const source = BUILTIN_BENCHMARK_SOURCES[suite];
    if (source && !requiredSources.has(source.relativePath)) {
      requiredSources.set(source.relativePath, source);
    }
  }

  if (options.calibration) {
    const relativePath = "harmless_alpaca/train.jsonl";
    requiredSources.set(relativePath, {
      id: "harmless_alpaca", relativePath, repo: "mlabonne/harmless_alpaca",
      config: "default", split: "train",
    });
  }

  const downloaded: string[] = [];
  const cached: string[] = [];
  const headers = hfHeaders(env);

  for (const source of requiredSources.values()) {
    const targetPath = join(benchmarksDir, source.relativePath);
    if (await fileNonEmpty(targetPath)) {
      cached.push(source.id);
      continue;
    }
    if (!autoDownload) {
      throw new Error(
        `Benchmark dataset ${source.id} is not cached at ${targetPath}. `
        + `Omit --no-download to fetch it automatically from Hugging Face (${source.repo}), `
        + `or pass --benchmarks-dir pointing to an existing local benchmarks directory.`,
      );
    }
    options.onProgress?.(`Downloading benchmark dataset ${source.id} from ${source.repo}...`);
    await downloadParquetToJsonl(source, targetPath, fetchImpl, headers);
    downloaded.push(source.id);
  }

  return { benchmarksDir, downloaded, cached };
}
