import { Command } from "commander";
import { isJsonMode, printJson } from "../output.js";
import { benchmarkStrategySchema, type BenchmarkStrategy } from "../local-runtime/contracts.js";
import { formatBenchmarkTable, runLocalBenchmark } from "../local-runtime/benchmark-runner.js";

export function registerBenchmarkCommand(program: Command, cwd: string): void {
  program
    .command("benchmark")
    .description("Run fast multiple-choice logprob benchmarks on a base model and/or LoRA adapter")
    .requiredOption("-m, --model <model>", "Base model ID or local path")
    .option("-a, --adapter <path>", "Optional LoRA adapter directory or model.tar.gz archive")
    .option("--compare", "Evaluate both the frozen base model and the adapter in one GPU load", false)
    .option(
      "-s, --suites <list>",
      "Comma-separated suite names, aliases (tiny, finance, commonsense, all), or JSONL paths",
      "all",
    )
    .option("-d, --benchmarks-dir <path>", "Directory for cached/local benchmark datasets (defaults to ~/.tuned-tensor/benchmarks)")
    .option("--no-download", "Disable automatic Hugging Face download of missing built-in benchmarks")
    .option(
      "--strategy <mode>",
      "Sampling strategy: static or adaptive (Fluid IRT/CAT)",
      (v): BenchmarkStrategy => benchmarkStrategySchema.parse(v),
      "static",
    )
    .option("--min-examples <n>", "Minimum examples per suite in adaptive mode", (v) => Number.parseInt(v, 10))
    .option("--max-examples <n>", "Maximum examples per suite", (v) => Number.parseInt(v, 10))
    .option("--target-se <n>", "Target ability standard error for early stopping in adaptive mode", (v) => Number.parseFloat(v))
    .option("--batch-size <n>", "Inference batch size", (v) => Number.parseInt(v, 10), 16)
    .option("--seed <n>", "Deterministic sampling seed", (v) => Number.parseInt(v, 10), 42)
    .option("--revision <sha>", "Pinned Hugging Face revision for uncertified base models")
    .option("-o, --output <path>", "Write JSON benchmark report to this path")
    .action(async (opts: {
      model: string;
      adapter?: string;
      compare?: boolean;
      suites: string;
      benchmarksDir?: string;
      download?: boolean;
      strategy?: BenchmarkStrategy;
      minExamples?: number;
      maxExamples?: number;
      targetSe?: number;
      batchSize?: number;
      seed?: number;
      revision?: string;
      output?: string;
    }) => {
      const report = await runLocalBenchmark({
        model: opts.model,
        revision: opts.revision,
        adapter: opts.adapter,
        compare: Boolean(opts.compare),
        suites: opts.suites.split(",").map(s => s.trim()).filter(Boolean),
        benchmarksDir: opts.benchmarksDir,
        autoDownload: opts.download !== false,
        onProgress: isJsonMode() ? undefined : (msg) => console.error(msg),
        strategy: opts.strategy,
        minExamples: opts.minExamples,
        maxExamples: opts.maxExamples,
        targetSe: opts.targetSe,
        batchSize: opts.batchSize,
        seed: opts.seed,
        outputPath: opts.output,
        cwd,
      });
      if (isJsonMode()) {
        printJson(report);
      } else {
        console.log(formatBenchmarkTable(report));
        if (opts.output) console.log(`\nSaved JSON report to ${opts.output}`);
      }
    });
}
