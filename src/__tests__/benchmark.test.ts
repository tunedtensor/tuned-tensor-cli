import { expect, it } from "vitest";
import { mkdtemp, mkdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parquetWriteBuffer } from "hyparquet-writer";
import { benchmarkReportSchema, evaluationConfigSchema } from "../local-runtime/contracts.js";
import { formatBenchmarkTable } from "../local-runtime/benchmark-runner.js";
import { ensureBenchmarkDatasets } from "../local-runtime/benchmark-datasets.js";
import { COMMAND_CATALOG } from "../command-catalog.js";
import { prepareCommand } from "../agent-command-action.js";

it("validates evaluation.benchmarks config and formats comparison tables", () => {
  const cfg = evaluationConfigSchema.parse({
    benchmarks: {
      suites: ["finance", "commonsense"],
      benchmarksDir: "../benchmarks",
      maxExamples: 250,
    },
  });
  expect(cfg.benchmarks).toMatchObject({
    suites: ["finance", "commonsense"],
    benchmarksDir: "../benchmarks",
    strategy: "static",
    maxExamples: 250,
    batchSize: 16,
    seed: 42,
  });

  const report = benchmarkReportSchema.parse({
    model: "Qwen/Qwen3.5-2B",
    adapter: "/tmp/model.tar.gz",
    seed: 42,
    duration_seconds: 18.4,
    cuda_device: "NVIDIA GB10",
    suites: {
      finance_mmlu_econ: {
        base: { correct: 174, total: 300, accuracy_pct: 58.0 },
        adapter: { correct: 180, total: 300, accuracy_pct: 60.0 },
        delta_pct: 2.0,
      },
    },
  });
  const table = formatBenchmarkTable(report);
  expect(table).toContain("finance_mmlu_econ");
  expect(table).toContain("58.00%");
  expect(table).toContain("60.00%");
  expect(table).toContain("+2.00 pts");
});

it("validates adaptive and tinyBenchmarks config, report schema, and table formatting", () => {
  const cfg = evaluationConfigSchema.parse({
    benchmarks: {
      suites: ["tiny", "mmlu"],
      benchmarksDir: "../benchmarks",
      strategy: "adaptive",
      minExamples: 32,
      maxExamples: 100,
      targetSe: 0.25,
    },
  });
  expect(cfg.benchmarks).toMatchObject({
    suites: ["tiny", "mmlu"],
    strategy: "adaptive",
    minExamples: 32,
    maxExamples: 100,
    targetSe: 0.25,
  });

  const report = benchmarkReportSchema.parse({
    model: "Qwen/Qwen3.5-2B",
    strategy: "adaptive",
    seed: 42,
    duration_seconds: 6.2,
    cuda_device: "NVIDIA GB10",
    suites: {
      tiny_mmlu: {
        base: {
          correct: 61,
          total: 100,
          accuracy_pct: 62.4,
          raw_accuracy_pct: 61.0,
          method: "tiny_anchor",
          pool_size: 14042,
        },
      },
      mmlu: {
        base: {
          correct: 28,
          total: 48,
          accuracy_pct: 61.8,
          raw_accuracy_pct: 58.33,
          method: "adaptive_irt",
          theta: 0.78,
          theta_se: 0.24,
          pool_size: 14042,
          stopped_early: true,
        },
      },
    },
  });

  const table = formatBenchmarkTable(report);
  expect(table).toContain("Strategy: adaptive");
  expect(table).toContain("100/14042");
  expect(table).toContain("tiny_anchor");
  expect(table).toContain("48/14042");
  expect(table).toContain("adaptive_irt (SE 0.24)");
  expect(table).toContain("62.40%");
  expect(table).toContain("61.80%");
});

it("exposes benchmark with tiny and adaptive flags to agent catalog and prepare_tt_command", async () => {
  const bench = COMMAND_CATALOG.find(cmd => cmd.path === "benchmark");
  expect(bench).toBeDefined();
  expect(bench!.options.join(" ")).toContain("--strategy");
  expect(bench!.options.join(" ")).toContain("--target-se");

  const workspace = await mkdtemp(join(tmpdir(), "tt-agent-bench-"));
  try {
    await mkdir(join(workspace, "benchmarks"));
    const prepared = await prepareCommand(workspace, {
      command: "benchmark",
      args: [
        "--model", "Qwen/Qwen3.5-2B",
        "--suites", "tiny,mmlu",
        "--strategy", "adaptive",
        "--min-examples", "32",
        "--max-examples", "100",
        "--target-se", "0.25",
        "--benchmarks-dir", "benchmarks",
      ],
    });
    expect(prepared.data.request.command).toBe("benchmark");
    expect(prepared.data.request.args).toContain("--strategy");
    expect(prepared.data.request.args).toContain("adaptive");
  } finally {
    await rm(workspace, { recursive: true, force: true });
  }
});

it("auto-downloads built-in benchmarks to default TT cache dir, reuses cache, and respects --no-download", async () => {
  const ttHome = await mkdtemp(join(tmpdir(), "tt-bench-cache-"));
  try {
    const parquetBuf = parquetWriteBuffer({
      columnData: [
        { name: "sentence", data: ["Revenue rose 20%.", "Losses widened."], type: "STRING" },
        { name: "label", data: [2n, 0n], type: "INT64" },
      ],
    });
    const fetchCalls: string[] = [];
    const mockFetch = (async (input: string | URL) => {
      const url = String(input);
      fetchCalls.push(url);
      if (url.endsWith("/parquet/default/train")) {
        return new Response(JSON.stringify(["https://example.test/0.parquet"]), { status: 200 });
      }
      if (url === "https://example.test/0.parquet") {
        return new Response(parquetBuf, { status: 200 });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;

    // 1. Offline mode fails clearly before download
    await expect(ensureBenchmarkDatasets({
      suites: ["finance_phrasebank"],
      autoDownload: false,
      env: { TUNED_TENSOR_HOME: ttHome },
      fetchImpl: mockFetch,
    })).rejects.toThrow(/not cached/);
    expect(fetchCalls).toHaveLength(0);

    // 2. Auto-download fetches Parquet, converts BigInt -> Number, and caches JSONL
    const first = await ensureBenchmarkDatasets({
      suites: ["finance_phrasebank"],
      env: { TUNED_TENSOR_HOME: ttHome },
      fetchImpl: mockFetch,
    });
    expect(first.benchmarksDir).toBe(join(ttHome, "benchmarks"));
    expect(first.downloaded).toEqual(["finance_phrasebank"]);
    expect(first.cached).toEqual([]);
    expect(fetchCalls).toHaveLength(2);

    const cachedFile = await readFile(join(ttHome, "benchmarks", "fin_phrasebank_2", "data.jsonl"), "utf8");
    const rows = cachedFile.trim().split("\n").map(line => JSON.parse(line));
    expect(rows).toEqual([
      { sentence: "Revenue rose 20%.", label: 2 },
      { sentence: "Losses widened.", label: 0 },
    ]);

    // 3. Second call reuses cache with zero network requests even with autoDownload=false
    const second = await ensureBenchmarkDatasets({
      suites: ["finance_phrasebank"],
      autoDownload: false,
      env: { TUNED_TENSOR_HOME: ttHome },
      fetchImpl: mockFetch,
    });
    expect(second.downloaded).toEqual([]);
    expect(second.cached).toEqual(["finance_phrasebank"]);
    expect(fetchCalls).toHaveLength(2);
  } finally {
    await rm(ttHome, { recursive: true, force: true });
  }
});
