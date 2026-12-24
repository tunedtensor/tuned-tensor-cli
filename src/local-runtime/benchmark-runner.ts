import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { benchmarkReportSchema, type BenchmarkReport, type BenchmarkStrategy } from "./contracts.js";
import { ensureBenchmarkDatasets } from "./benchmark-datasets.js";
import {
  minimalMachineLearningEnvironment,
  withOfflineHuggingFaceCacheEnvironment,
} from "./huggingface-cache.js";
import { resolveTrainingModel } from "./model-registry.js";
import {
  buildBundledPythonCommand,
  runLoggedProcess,
  withBundledPythonEnvironment,
} from "./process-runner.js";

export interface LocalBenchmarkOptions {
  model: string;
  revision?: string;
  adapter?: string;
  compare?: boolean;
  suites: string[];
  benchmarksDir?: string;
  autoDownload?: boolean;
  onProgress?: (message: string) => void;
  strategy?: BenchmarkStrategy;
  minExamples?: number;
  maxExamples?: number;
  targetSe?: number;
  batchSize?: number;
  seed?: number;
  outputPath?: string;
  logPath?: string;
  cwd?: string;
  timeoutMs?: number;
}

export async function runLocalBenchmark(options: LocalBenchmarkOptions): Promise<BenchmarkReport> {
  const cwd = options.cwd ?? process.cwd();
  const resolvedModel = resolveTrainingModel(options.model);
  const revision = options.revision ?? resolvedModel.defaultRevision;
  const tempDir = options.outputPath && options.logPath
    ? undefined
    : await mkdtemp(join(tmpdir(), "tt-benchmark-"));
  const outputPath = options.outputPath
    ? resolve(cwd, options.outputPath)
    : join(tempDir!, "benchmark-report.json");
  const logPath = options.logPath
    ? resolve(cwd, options.logPath)
    : join(tempDir!, "benchmark.log");

  const { benchmarksDir } = await ensureBenchmarkDatasets({
    suites: options.suites,
    benchmarksDir: options.benchmarksDir,
    cwd,
    autoDownload: options.autoDownload,
    onProgress: options.onProgress,
  });

  const args = [
    "--model", resolvedModel.id,
    "--suites", options.suites.join(","),
    "--benchmarks-dir", benchmarksDir,
    "--batch-size", String(options.batchSize ?? 16),
    "--seed", String(options.seed ?? 42),
    "--output", outputPath,
  ];
  if (revision) args.push("--revision", revision);
  if (options.adapter) args.push("--adapter", resolve(cwd, options.adapter));
  if (options.compare) args.push("--compare");
  if (options.strategy) args.push("--strategy", options.strategy);
  if (options.minExamples !== undefined) args.push("--min-examples", String(options.minExamples));
  if (options.maxExamples !== undefined) args.push("--max-examples", String(options.maxExamples));
  if (options.targetSe !== undefined) args.push("--target-se", String(options.targetSe));

  const cmd = buildBundledPythonCommand("benchmark.py", args);
  const env = await withOfflineHuggingFaceCacheEnvironment(
    withBundledPythonEnvironment(minimalMachineLearningEnvironment(process.env)),
    undefined,
  );

  try {
    const result = await runLoggedProcess({
      command: cmd.command,
      commandArgs: cmd.commandArgs,
      cwd,
      env,
      logPath,
      stage: "benchmark",
      timeoutMs: options.timeoutMs ?? 1_800_000,
    });
    if (result.exitCode !== 0) {
      const logTail = await readFile(logPath, "utf8")
        .then(text => text.trim().split("\n").slice(-15).join("\n"))
        .catch(() => "");
      throw new Error(
        `Local benchmark failed with exit code ${result.exitCode}.${logTail ? `\n${logTail}` : ""}`,
      );
    }
    const raw = JSON.parse(await readFile(outputPath, "utf8")) as unknown;
    return benchmarkReportSchema.parse(raw);
  } finally {
    if (tempDir) {
      await rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
  }
}

export function formatBenchmarkTable(report: BenchmarkReport): string {
  const names = Object.keys(report.suites);
  const hasBase = names.some(name => report.suites[name]?.base !== undefined);
  const hasAdapter = names.some(name => report.suites[name]?.adapter !== undefined);
  const hasMethod = names.some(
    name => (report.suites[name]?.adapter?.method ?? report.suites[name]?.base?.method) !== undefined,
  );
  const lines: string[] = [];
  lines.push(`Model: ${report.model}${report.adapter ? ` + adapter (${report.adapter})` : ""}`);
  const meta: string[] = [];
  if (report.cuda_device) meta.push(`Device: ${report.cuda_device} (${report.duration_seconds}s)`);
  if (report.strategy && report.strategy !== "static") meta.push(`Strategy: ${report.strategy}`);
  if (meta.length > 0) lines.push(meta.join(" | "));
  lines.push("");
  const headers = ["Suite", "Samples"];
  if (hasMethod) headers.push("Method");
  if (hasBase) headers.push("Base");
  if (hasAdapter) headers.push("Adapter");
  if (hasBase && hasAdapter) headers.push("Delta");
  const rows: string[][] = [headers];
  for (const name of names) {
    const entry = report.suites[name]!;
    const primary = entry.adapter ?? entry.base;
    const total = primary?.total ?? 0;
    const samplesCell = primary?.pool_size && primary.pool_size > total
      ? `${total}/${primary.pool_size}`
      : String(total);
    const row = [name, samplesCell];
    if (hasMethod) {
      const m = primary?.method ?? "static";
      const se = primary?.theta_se !== undefined ? ` (SE ${primary.theta_se.toFixed(2)})` : "";
      row.push(`${m}${se}`);
    }
    if (hasBase) row.push(entry.base ? `${entry.base.accuracy_pct.toFixed(2)}%` : "—");
    if (hasAdapter) row.push(entry.adapter ? `${entry.adapter.accuracy_pct.toFixed(2)}%` : "—");
    if (hasBase && hasAdapter) {
      row.push(entry.delta_pct !== undefined
        ? `${entry.delta_pct >= 0 ? "+" : ""}${entry.delta_pct.toFixed(2)} pts`
        : "—");
    }
    rows.push(row);
  }
  const widths = headers.map((_, col) => Math.max(...rows.map(row => row[col]!.length)));
  for (const [index, row] of rows.entries()) {
    lines.push(row.map((cell, col) => cell.padEnd(widths[col]!)).join("  "));
    if (index === 0) lines.push(widths.map(width => "-".repeat(width)).join("  "));
  }
  return lines.join("\n");
}
