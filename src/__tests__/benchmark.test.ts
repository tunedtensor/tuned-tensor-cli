import { expect, it } from "vitest";
import { benchmarkReportSchema, evaluationConfigSchema } from "../local-runtime/contracts.js";
import { formatBenchmarkTable } from "../local-runtime/benchmark-runner.js";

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
