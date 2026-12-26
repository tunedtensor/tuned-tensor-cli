import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createProgram } from "../cli.js";
import { foregroundSpecPath, loadForegroundProject } from "../local-runtime/project-workflow.js";
import { validateProject } from "../local-runtime/validate-project.js";
import { runCompressionPipeline } from "../local-runtime/compression-runner.js";
import * as prefetch from "../local-runtime/prefetch.js";
import * as datasets from "../local-runtime/benchmark-datasets.js";
import * as processes from "../local-runtime/process-runner.js";
import { buildBundledPythonCommand } from "../local-runtime/process-runner.js";
import { setJsonMode } from "../output.js";
import { inspectLocalSpec } from "../spec-workspace.js";

const builtin = "builtin:qwen35-4b-int4";
const source = await readFile(foregroundSpecPath(builtin), "utf8");
const original = JSON.parse(source);
let root: string;
let file: string;

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "tt-compression-"));
  file = join(root, "tunedtensor.json");
  await writeFile(file, source);
});

afterEach(async () => {
  vi.restoreAllMocks();
  setJsonMode(false);
  await rm(root, { recursive: true, force: true });
});

describe("compression spec", () => {
  it("validates a copied community spec through both validation paths", async () => {
    expect((await inspectLocalSpec(root)).validation.valid).toBe(true);
    expect(await validateProject(file, undefined, root, vi.fn())).toMatchObject({
      ok: true, engine: "compression", base_model: original.base_model,
    });
  });

  it("plans the bundled and copied specs identically without downloads or outputs", async () => {
    const fetch = vi.spyOn(prefetch, "prefetchBaseModel").mockRejectedValue(new Error("unexpected download"));
    const log = vi.spyOn(console, "log").mockImplementation(() => {});
    const out = join(root, "dry");
    for (const path of [file, builtin]) {
      await createProgram("test").parseAsync(["--json", "pipeline", "run", "--dry-run", "--spec", path, "--output", out], { from: "user" });
      const plan = JSON.parse(log.mock.calls.at(-1)![0]);
      expect(plan).toMatchObject({ ...original, dry_run: true });
      expect(plan.steps.map((step: { id: string }) => step.id)).toEqual(["prefetch", "quantize", "distill", "benchmark", "compare"]);
    }
    expect(fetch).not.toHaveBeenCalled();
    await expect(readFile(join(out, "tunedtensor.json"))).rejects.toMatchObject({ code: "ENOENT" });
  });

  it.each([
    { revision: "a".repeat(40) }, { base_model: "other/repo" }, { command: "echo hello" },
    { distillation: { ...original.distillation, steps: 0 } },
    { evaluation: { ...original.evaluation, seeds: [42, 42] } },
    { runtime: { gpu: {} } },
  ])("rejects unsupported inputs %j", async changes => {
    await writeFile(file, JSON.stringify({ ...original, ...changes }));
    await expect(loadForegroundProject(file)).rejects.toThrow();
    expect((await inspectLocalSpec(root)).validation.valid).toBe(false);
  });

  it("fails closed on legacy overrides, partial execution and output collisions", async () => {
    for (const options of [{ resume: root }, { requested: {} }, { selection: { skip: ["benchmark"] } }]) {
      await expect(loadForegroundProject(file, options)).rejects.toThrow(/full local spec/);
    }
    const project = await loadForegroundProject(file);
    if (!("compression" in project)) throw new Error("expected compression");
    await expect(runCompressionPipeline(project, root)).rejects.toMatchObject({ code: "EEXIST" });
    await writeFile(join(root, "local-runner.json"), '{"dryRun":true}');
    await expect(loadForegroundProject(file)).rejects.toThrow(/full local spec/);
  });

  it.each([true, false])("runs the verified checkpoint and saves the exact planned spec, KD %s", async enabled => {
    const spec = { ...original, distillation: enabled ? original.distillation : null };
    await writeFile(file, JSON.stringify(spec));
    const project = await loadForegroundProject(file);
    if (!("compression" in project)) throw new Error("expected compression");
    expect(project.plan.steps.some(step => step.id === "distill")).toBe(enabled);
    await writeFile(file, "{}");
    const out = join(root, "run");
    vi.spyOn(prefetch, "prefetchBaseModel").mockResolvedValue({
      snapshot_path: root, snapshot_revision: spec.revision, ok: true,
      status: "completed", artifact_dir: out, base_model: spec.base_model,
    });
    const data = vi.spyOn(datasets, "ensureBenchmarkDatasets").mockResolvedValue({
      benchmarksDir: root, downloaded: [], cached: [],
    });
    vi.spyOn(processes, "runLoggedProcess").mockImplementation(async args => {
      expect(args.env?.HF_HUB_OFFLINE).toBe("1");
      expect(args.env?.HF_TOKEN).toBeUndefined();
      if (args.stage === "preflight") return { exitCode: 0, stdout: "", stderr: "" };
      expect(args.commandArgs.some(arg => arg.endsWith("compress.py"))).toBe(true);
      const score = { accuracy_pct: 75, retained_pct: 100, pilot_pass: true, correct: 1500, total: 2000 };
      await writeFile(join(out, "report.json"), JSON.stringify({
        combined: { bf16: score, packed: score, ...(enabled ? { distilled: score } : {}) },
        training: { teacher_bytes: 100, packed_bytes: 30, ...(enabled ? { correction_bytes: 1 } : {}) },
      }));
      return { exitCode: 0, stdout: "", stderr: "" };
    });
    const result = await runCompressionPipeline(project, out);
    expect(data).toHaveBeenCalledWith(expect.objectContaining({ calibration: enabled }));
    expect(await readFile(join(out, "tunedtensor.json"), "utf8")).toBe(JSON.stringify(spec));
    expect(result.combined.packed.total).toBe(2000);
  });
});

describe("Muse Glimmer 1.5 compression", () => {
  it("plans a standalone Q4_K_M export only for the pinned Muse model", async () => {
    const run = await loadForegroundProject(foregroundSpecPath("builtin:muse15-30b-gguf"));
    if (!("compression" in run)) throw new Error("expected compression");
    expect(run.document).toMatchObject({
      quantization: "q4_k_m", distillation: null, evaluation: { generated: "muse-512" },
    });
    await writeFile(file, JSON.stringify({ ...original, quantization: "q4_k_m", distillation: null }));
    await expect(loadForegroundProject(file)).rejects.toThrow();
    await writeFile(file, JSON.stringify({ ...run.document, distillation: original.distillation }));
    await expect(loadForegroundProject(file)).rejects.toThrow();
  });

  it("pins the text compression example without certifying unrelated training workflows", async () => {
    const path = foregroundSpecPath("builtin:muse15-30b-int4");
    const run = await loadForegroundProject(path);
    if (!("compression" in run)) throw new Error("expected compression");
    expect(run.document).toMatchObject({
      base_model: "meta-models/Muse-Glimmer-1.5-30B",
      revision: "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
      quantization: "int4", distillation: null, evaluation: { ...original.evaluation, generated: "muse-512" },
    });
    expect(run.plan.steps.map(step => step.id)).toEqual(["prefetch", "quantize", "benchmark", "compare"]);
    expect(buildBundledPythonCommand("compress.py", ["--muse-512"]).commandArgs).toContain("muse-eval");
    expect(buildBundledPythonCommand("compress.py").commandArgs).not.toContain("muse-eval");
    for (const patch of [{ revision: original.revision }, { quantization: "int4-ternary-up" }, { distillation: original.distillation }]) {
      await writeFile(file, JSON.stringify({ ...run.document, ...patch }));
      await expect(loadForegroundProject(file)).rejects.toThrow();
    }
  });
});
