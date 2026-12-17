import { prepareLocalPipelineAction } from "../local-pipeline-action.js";
import { pipelineFromFoundationHyperparameters } from "../pipeline.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { createProgram } from "../cli.js";
import { setJsonMode } from "../output.js";
import * as foundationRunner from "../local-runtime/foundation-runner.js";
import { localConfigPath } from "../local-runtime/project-workflow.js";

afterEach(() => {
  setJsonMode(false);
  vi.restoreAllMocks();
});

describe("pipeline commands", () => {
  it("uses an explicit config or discovers local-runner.json beside the spec", () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-config-"));
    const spec = join(dir, "tunedtensor.json");
    const adjacent = join(dir, "local-runner.json");
    writeFileSync(spec, "{}");
    try {
      expect(localConfigPath(undefined, spec)).toBeUndefined();
      writeFileSync(adjacent, "{}");
      expect(localConfigPath(undefined, spec)).toBe(adjacent);
      expect(localConfigPath("custom.json", spec)).toBe(join(process.cwd(), "custom.json"));
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("initializes a canonical recipe and emits a resolved dry-run JSON plan without execution", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const file = join(dir, "pipeline.json");
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    try {
      const program = createProgram("test");
      program.exitOverride();
      await program.parseAsync(["node", "tt", "pipeline", "init", "--file", file]);
      expect(JSON.parse(readFileSync(file, "utf8"))).toMatchObject({ version: 1, name: "default-local" });

      await program.parseAsync(["node", "tt", "--json", "pipeline", "run", "--dry-run", "--file", file]);
      const output = JSON.parse(log.mock.calls.at(-1)?.[0] as string);
      expect(output.dry_run).toBe(true);
      expect(output.steps[0]).toMatchObject({ id: "baseline", target: "local" });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("derives the canonical adapter pipeline from a spec when no recipe file exists", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-adapter-spec-pipeline-"));
    const spec = join(dir, "tunedtensor.json");
    writeFileSync(spec, JSON.stringify({
      name: "Sentiment",
      base_model: "Qwen/Qwen3.5-2B",
      system_prompt: "Classify sentiment.",
      guidelines: ["Return one label."],
      examples: [
        { input: "Great", output: "positive" },
        { input: "Awful", output: "negative" },
      ],
    }));
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    try {
      const program = createProgram("test");
      program.exitOverride();
      await program.parseAsync([
        "node", "tt", "--json", "pipeline", "run", "--dry-run",
        "--spec", spec,
      ]);
      expect(JSON.parse(log.mock.calls.at(-1)?.[0] as string)).toMatchObject({
        dry_run: true,
        name: "default-local",
        steps: [
          { id: "baseline", uses: "evaluate", target: "local" },
          { id: "train", uses: "train", target: "local" },
          { id: "candidate", uses: "evaluate", target: "local" },
          { id: "compare", uses: "compare", target: "local" },
        ],
      });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects unsupported foundation steps in a spec-backed plan and preview before dispatch", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-preview-"));
    const path = join(dir, "tunedtensor.json");
    const spec = JSON.parse(readFileSync("examples/single-spec/foundation/tunedtensor.json", "utf8"));
    spec.pipeline = pipelineFromFoundationHyperparameters(spec.name, spec.foundation);
    spec.pipeline.steps.push({
      id: "compare", uses: "compare", target: "local",
      with: { before: { from: "bpb.report" }, after: { from: "chat.report" } },
    });
    writeFileSync(path, JSON.stringify(spec));
    const execute = vi.spyOn(foundationRunner, "runFoundationPipeline");
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    try {
      await expect(prepareLocalPipelineAction({ workspaceRoot: dir, dryRun: true }))
        .rejects.toThrow(/does not implement compare/);
      for (const command of [["run", "--dry-run"], ["plan"], ["validate"]]) {
        await expect(createProgram("test").exitOverride().parseAsync([
          "node", "tt", "pipeline", ...command, "--spec", path,
        ])).rejects.toThrow(/does not implement compare/);
      }
      await createProgram("test").parseAsync([
        "node", "tt", "--json", "pipeline", "run", "--dry-run", "--skip", "compare", "--spec", path,
      ]);
      expect(JSON.parse(String(log.mock.calls.at(-1)?.[0])).steps).toHaveLength(6);
      expect(execute).not.toHaveBeenCalled();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("initializes a foundation recipe and dry-runs a spec-generated DAG", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const file = join(dir, "pipeline.json");
    const spec = join(dir, "tunedtensor.json");
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    try {
      const program = createProgram("test");
      program.exitOverride();
      await program.parseAsync(["node", "tt", "pipeline", "init", "--engine", "foundation", "--file", file]);
      expect(JSON.parse(readFileSync(file, "utf8"))).toMatchObject({
        version: 1,
        runtime: { engine: "foundation" },
      });

      writeFileSync(spec, JSON.stringify({
        engine: "foundation",
        name: "Tiny GPT",
        system_prompt: "You are a helpful assistant.",
        guidelines: ["Answer directly."],
        constraints: [],
        examples: [
          { input: "Hello", output: "Hi there." },
          { input: "Thanks", output: "You're welcome." },
        ],
        foundation: {
          depth: 2,
          pretrain_steps: 2,
          finetune_steps: 2,
          rl_steps: 0,
          vocab_size: 256,
          max_chars: 20_000,
          sequence_length: 64,
          batch_size: 2,
          nproc_per_node: 1,
        },
      }));

      await program.parseAsync([
        "node", "tt", "--json", "pipeline", "run", "--dry-run",
        "--spec", spec,
      ]);
      const output = JSON.parse(log.mock.calls.at(-1)?.[0] as string);
      expect(output.dry_run).toBe(true);
      expect(output.steps[0]).toMatchObject({ id: "tokenize", uses: "tokenize", target: "local" });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects a leftover adapter pipeline file when --spec is foundation", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const spec = join(dir, "tunedtensor.json");
    const pipeline = join(dir, "tunedtensor.pipeline.json");
    writeFileSync(
      spec,
      JSON.stringify({
        engine: "foundation",
        name: "foundation-spec",
        system_prompt: "Answer questions.",
        guidelines: [],
        constraints: [],
        examples: [
          { input: "hello", output: "world" },
          { input: "thanks", output: "you are welcome" },
        ],
        foundation: {
          vocab_size: 256,
          max_chars: 20000,
          depth: 2,
          pretrain_steps: 2,
          finetune_steps: 2,
          rl_steps: 0,
          batch_size: 2,
          sequence_length: 64,
          nproc_per_node: 1,
        },
      }),
    );
    writeFileSync(
      pipeline,
      JSON.stringify({
        version: 1,
        name: "adapter",
        target: "local",
        steps: [{ id: "baseline", uses: "evaluate", with: { model: "base" } }],
      }),
    );
    const program = createProgram("test");
    program.exitOverride();
    try {
      await expect(
        program.parseAsync(["node", "tt", "pipeline", "validate", "--spec", spec, "--file", pipeline]),
      ).rejects.toThrow(/is an adapter recipe/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects a leftover foundation pipeline file when --spec is adapter", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const spec = join(dir, "tunedtensor.json");
    const pipeline = join(dir, "tunedtensor.pipeline.json");
    writeFileSync(
      spec,
      JSON.stringify({
        name: "adapter-spec",
        base_model: "Qwen/Qwen3.5-2B",
        system_prompt: "Answer questions.",
        guidelines: [],
        constraints: [],
        examples: [
          { input: "hello", output: "world" },
          { input: "thanks", output: "you are welcome" },
        ],
      }),
    );
    const program = createProgram("test");
    program.exitOverride();
    try {
      await program.parseAsync(["node", "tt", "pipeline", "init", "--engine", "foundation", "--file", pipeline]);
      await expect(
        program.parseAsync(["node", "tt", "pipeline", "validate", "--spec", spec, "--file", pipeline]),
      ).rejects.toThrow(/is a foundation recipe/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("validate uses the default spec so leftover adapter pipelines fail beside a foundation spec", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const cwd = process.cwd();
    writeFileSync(
      join(dir, "tunedtensor.json"),
      JSON.stringify({
        engine: "foundation",
        name: "foundation-spec",
        system_prompt: "Answer questions.",
        guidelines: [],
        constraints: [],
        examples: [
          { input: "hello", output: "world" },
          { input: "thanks", output: "you are welcome" },
        ],
        foundation: {
          vocab_size: 256,
          max_chars: 20000,
          depth: 2,
          pretrain_steps: 2,
          finetune_steps: 2,
          rl_steps: 0,
          batch_size: 2,
          sequence_length: 64,
          nproc_per_node: 1,
        },
      }),
    );
    writeFileSync(
      join(dir, "tunedtensor.pipeline.json"),
      JSON.stringify({
        version: 1,
        name: "adapter",
        target: "local",
        steps: [{ id: "baseline", uses: "evaluate", with: { model: "base" } }],
      }),
    );
    const program = createProgram("test");
    program.exitOverride();
    try {
      process.chdir(dir);
      await expect(program.parseAsync(["node", "tt", "pipeline", "validate", "--file", "tunedtensor.pipeline.json"])).rejects.toThrow(/is an adapter recipe/);
    } finally {
      process.chdir(cwd);
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("runs a foundation spec without throwing the old not-wired error", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-"));
    const spec = join(dir, "tunedtensor.json");
    writeFileSync(spec, JSON.stringify({
      engine: "foundation",
      name: "Tiny GPT",
      system_prompt: "You are a helpful assistant.",
      guidelines: ["Answer directly."],
      constraints: [],
      examples: [
        { input: "Hello", output: "Hi there." },
        { input: "Thanks", output: "You're welcome." },
      ],
      foundation: {
        depth: 2,
        pretrain_steps: 2,
        finetune_steps: 2,
        rl_steps: 0,
        vocab_size: 256,
        max_chars: 20_000,
        sequence_length: 64,
        batch_size: 2,
        nproc_per_node: 1,
      },
    }));
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    const execute = vi.spyOn(foundationRunner, "runFoundationPipeline").mockResolvedValue({
      status: "succeeded",
      report_path: join(dir, "report.json"),
      steps: [],
    });
    writeFileSync(join(dir, "local-runner.json"), JSON.stringify({
      gpu: { provider: "aws", instanceId: "i-1234567890abcdef0", user: "ubuntu" },
    }));
    const program = createProgram("test");
    program.exitOverride();
    try {
      await program.parseAsync([
        "node", "tt", "--json", "pipeline", "run",
        "--spec", spec,
        "--resume", join(dir, "foundation-run"),
      ]);
      expect(execute).toHaveBeenCalledOnce();
      expect(execute).toHaveBeenCalledWith(expect.objectContaining({
        outputDir: join(dir, "foundation-run"),
        resume: true,
        gpu: expect.objectContaining({ provider: "aws", instanceId: "i-1234567890abcdef0" }),
      }));
      const output = JSON.parse(log.mock.calls.at(-1)?.[0] as string);
      expect(output.status).toBe("succeeded");
      expect(output.report_path).toBe(join(dir, "report.json"));
      // The detached supervisor parses the complete stream, not its last line.
      expect(JSON.parse(log.mock.calls.map(call => call[0]).join("\n"))).toEqual(output);
      execute.mockClear();
      writeFileSync(join(dir, "local-runner.json"), JSON.stringify({
        dryRun: true,
        gpu: { provider: "aws", instanceId: "i-1234567890abcdef0", user: "ubuntu" },
      }));
      await createProgram("test").parseAsync(["node", "tt", "--json", "pipeline", "run", "--spec", spec]);
      expect(execute).not.toHaveBeenCalled();
      expect(JSON.parse(log.mock.calls.at(-1)?.[0] as string)).toMatchObject({
        dry_run: true,
        gpu: { provider: "aws", instanceId: "i-1234567890abcdef0" },
      });

    } finally {
      execute.mockRestore();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("rejects run requests without --dry-run in this side-effect-free slice", async () => {
    const program = createProgram("test");
    program.exitOverride();
    await expect(program.parseAsync(["node", "tt", "pipeline", "run"])).rejects.toBeDefined();
  });

  it("attaches host_warnings from a cached hardware snapshot", async () => {
    const dir = mkdtempSync(join(tmpdir(), "tt-pipeline-host-"));
    const home = join(dir, "home");
    mkdirSync(join(home, ".tuned-tensor"), { recursive: true });
    writeFileSync(join(home, ".tuned-tensor", "hardware.json"), JSON.stringify({
      version: 1,
      collected_at: new Date().toISOString(),
      quick: true,
      inventory: { collected_at: new Date().toISOString(), quick: true },
      capabilities: {
        cuda_available: false,
        adapters: [{
          id: "Qwen/Qwen3.5-2B",
          train: { status: "not_possible", reason: "LoRA training requires CUDA" },
          finetune: { status: "not_possible", reason: "LoRA training requires CUDA" },
          inference: { status: "ready", reason: "CPU inference" },
        }],
        foundation: {
          train: { status: "not_possible", reason: "CUDA required" },
          finetune: { status: "not_possible", reason: "CUDA required" },
        },
      },
      summary: "CUDA no",
    }));
    const file = join(dir, "pipeline.json");
    const spec = join(dir, "tunedtensor.json");
    writeFileSync(spec, JSON.stringify({
      name: "Support",
      base_model: "Qwen/Qwen3.5-2B",
      system_prompt: "Classify.",
      examples: [{ input: "a", output: "b" }, { input: "c", output: "d" }],
    }));
    const previousHome = process.env.TUNED_TENSOR_HOME;
    const log = vi.spyOn(console, "log").mockImplementation(() => undefined);
    const warn = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      process.env.TUNED_TENSOR_HOME = join(home, ".tuned-tensor");
      const program = createProgram("test");
      program.exitOverride();
      await program.parseAsync(["node", "tt", "pipeline", "init", "--file", file]);
      await program.parseAsync(["node", "tt", "--json", "pipeline", "plan", "--file", file, "--spec", spec]);
      const output = JSON.parse(log.mock.calls.at(-1)?.[0] as string);
      expect(output.host_warnings?.some((warning: string) => /Qwen\/Qwen3.5-2B train is not_possible/i.test(warning))).toBe(true);
    } finally {
      if (previousHome === undefined) delete process.env.TUNED_TENSOR_HOME;
      else process.env.TUNED_TENSOR_HOME = previousHome;
      rmSync(dir, { recursive: true, force: true });
    }
    expect(warn).toBeDefined();
  });
});
