import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import * as processes from "../local-runtime/process-runner.js";
import { createQuantizer, type QuantizationPlan } from "../local-runtime/quantization.js";
import { verifyBundle } from "../local-runtime/model-bundle.js";
import { quantizationBackends, quantizeModel } from "../local-runtime/quantize.js";
import { linearQuantizer } from "./fixtures/linear-quantizer.js";

const backends = [...quantizationBackends, linearQuantizer];
const extended = createQuantizer(backends);
const foundation = { depth: 2, width: 64, heads: 8, vocab_size: 128, sequence_length: 64 };
let root: string, source: string, output: string;

beforeEach(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "tt-quantize-contract-")));
  source = join(root, "input");
  output = join(root, "output");
  await mkdir(source);
  vi.stubEnv("TT_LLAMA_CPP", root);
  vi.stubEnv("HF_TOKEN", "private");
});
afterEach(async () => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  await rm(root, { recursive: true, force: true });
});

async function linearModel() {
  const data = Buffer.alloc(16);
  [-127, -0.75, 0, 100.25].forEach((w, i) => data.writeFloatLE(w, i * 4));
  await writeFile(join(source, "weights.f32"), data);
}

const fixtures = [
  { id: "onnx", kind: "foundation", format: "onnx-int8", file: "model.onnx" },
  { id: "gguf", kind: "gguf", format: "q4_k_m", file: "model.gguf" },
  { id: "linear", kind: "decision", format: "linear-int8", file: "linear.bin" },
];

describe("quantization backend contract", () => {
  it("covers every registered implementation", () => {
    expect(backends.map(b => b.id).sort()).toEqual(fixtures.map(f => f.id).sort());
  });

  it.each(fixtures)("$id publishes a verified model with a matching manifest", async ({ id, kind, format, file }) => {
    const tokenizer = join(source, "tokenizer.json");
    if (id === "onnx") {
      await writeFile(join(source, "config.json"), JSON.stringify(foundation));
      await writeFile(join(source, "model.safetensors"), Buffer.alloc(16));
      await writeFile(tokenizer, "{}");
    } else if (id === "gguf") {
      await writeFile(join(source, "config.json"), "{}");
    } else {
      await linearModel();
    }
    const worker = vi.spyOn(processes, "runLoggedProcess").mockImplementation(async ({ commandArgs, env }) => {
      expect(env?.HF_TOKEN).toBeUndefined();
      expect(env?.HF_HUB_OFFLINE).toBe("1");
      expect(await readdir(root)).not.toContain("output");
      const bundle = commandArgs.at(id === "onnx" ? -1 : -3)!;
      if (id === "onnx") {
        await writeFile(join(bundle, "config.json"), JSON.stringify(foundation));
        await writeFile(join(bundle, "tokenizer.json"), "{}");
        expect(commandArgs.slice(-3)).toEqual([source, tokenizer, bundle]);
      } else {
        expect(commandArgs.slice(-4)).toEqual([source, bundle, "--format", format]);
        await writeFile(join(bundle, "sizes.json"), JSON.stringify({ source_bytes: 16 }));
      }
      await writeFile(join(bundle, file), Buffer.alloc(8));
      return { exitCode: 0, stderr: "" };
    });
    const options = id === "onnx" ? { tokenizer } : id === "linear" ? { format: "LINEAR-INT8" } : {};
    const report = await extended(source, { output, ...options });
    const bytes = await readFile(join(output, file));
    if (id === "linear") {
      expect(bytes.readFloatLE()).toBe(1);
      expect([...bytes.subarray(4)]).toEqual([129, 255, 0, 100]);
    }
    const sidecars = id === "onnx" ? ["config.json", "tokenizer.json"] : [];
    const hashes = await Promise.all(sidecars.map(async name =>
      [name, createHash("sha256").update(await readFile(join(output, name))).digest("hex")]));
    const manifest = { schema_version: 1, backend: id, kind, file, format,
      ...(hashes.length ? { support_sha256: Object.fromEntries(hashes) } : {}), source_bytes: 16, model_bytes: 8, reduction_percent: 50,
      sha256: createHash("sha256").update(bytes).digest("hex") };
    expect(report).toEqual({ output, ...manifest });
    expect(JSON.parse(await readFile(join(output, "quantization.json"), "utf8"))).toEqual(manifest);
    expect((await readdir(output)).sort()).toEqual([file, "quantization.json", ...sidecars].sort());
    await expect(verifyBundle(output, backends.flatMap(b => b.layouts))).resolves.toMatchObject({
      ok: true, integrity: "verified", backend: id, kind, format,
    });
    expect((await readdir(root)).sort()).toEqual(["input", "output"]);
    await expect(extended(source, { output, ...options })).rejects.toThrow(/overwrite/);
    await expect(extended(source, { ...options, output: join(source, "new") })).rejects.toThrow(/outside/);
    expect(worker).toHaveBeenCalledTimes(id === "linear" ? 0 : 1);
  });

  it("allows explicit opt-in alongside the existing default without enabling the fixture in production", async () => {
    await linearModel();
    await writeFile(join(source, "config.json"), JSON.stringify(foundation));
    await expect(quantizeModel(source, { output, format: "linear-int8" })).rejects.toThrow(/onnx-int8/);
    await expect(extended(source, { output })).rejects.toThrow(/--tokenizer/);
    await expect(extended(source, { output, format: "linear-int8" })).resolves.toMatchObject({ kind: "decision" });
  });

  it("never tries the default worker when an explicit backend fails validation", async () => {
    await writeFile(join(source, "config.json"), "{}");
    await writeFile(join(source, "weights.f32"), "bad");
    const worker = vi.spyOn(processes, "runLoggedProcess");
    await expect(extended(source, { output, format: "linear-int8" })).rejects.toThrow(/float32/);
    expect(worker).not.toHaveBeenCalled();
    expect(await readdir(root)).toEqual(["input"]);
  });

  it("rejects duplicate IDs, invalid format declarations and conflicting claims", async () => {
    const other = { ...linearQuantizer, id: "other" };
    expect(() => createQuantizer([...backends, linearQuantizer])).toThrow(/unique/);
    expect(() => createQuantizer([{ ...other, defaultFormat: "missing" }])).toThrow(/formats/);
    expect(() => createQuantizer([{ ...other, layouts: [] }])).toThrow(/formats/);
    await linearModel();
    await expect(extended(source, { output })).rejects.toThrow(/--format/);
    await expect(createQuantizer([...backends, other])(source, { output, format: "linear-int8" })).rejects.toThrow(/Ambiguous/);
    const defaults = [linearQuantizer, other].map(b => ({ ...b, defaultFormat: "linear-int8" }));
    await expect(createQuantizer(defaults)(source, { output })).rejects.toThrow(/Ambiguous/);
    expect(await readdir(root)).toEqual(["input"]);
  });

  it("directs a bare decision checkpoint to the full run even with an explicit format", async () => {
    await writeFile(join(source, "rl_agent_config.json"), "{}");
    await expect(quantizeModel(source, { output, format: "onnx-int8" })).rejects.toThrow(/full decision run/);
    expect(await readdir(root)).toEqual(["input"]);
  });

  it("rejects mismatched options and mixed artifacts before launching a worker", async () => {
    const worker = vi.spyOn(processes, "runLoggedProcess");
    await expect(extended(source, { output })).rejects.toThrow(/Unrecognized/);
    await writeFile(join(source, "config.json"), "{}");
    await expect(extended(source, { output, base: source })).rejects.toThrow(/LoRA/);
    await expect(extended(source, { output, checkHoldout: true })).rejects.toThrow(/decision run/);
    await expect(extended(source, { output, tokenizer: source })).rejects.toThrow(/foundation/);
    await writeFile(join(source, "adapter_config.json"), "{}");
    await expect(extended(source, { output: join(root, "child"), base: root })).rejects.toThrow(/outside/);
    await writeFile(join(source, "config.json"), JSON.stringify(foundation));
    await expect(extended(source, { output })).rejects.toThrow(/Ambiguous/);
    expect(worker).not.toHaveBeenCalled();
  });
});

function custom(exportAndVerify: QuantizationPlan["exportAndVerify"], file = "model.bin") {
  return createQuantizer([{
    id: "custom", layouts: [{ kind: "custom", formats: ["custom"], file }], defaultFormat: "custom", matches: () => true,
    async prepare() { return { kind: "custom", exportAndVerify }; },
  }]);
}

it.each(["../escape", "/absolute", "sub\\model", "quantization.json"])("rejects unsafe model name %s before export", async file => {
  const run = vi.fn();
  await expect(custom(run, file)(source, { output })).rejects.toThrow(/plan/);
  expect(run).not.toHaveBeenCalled();
});

it.each(["missing", "empty", "large", "directory", "bad size", "probe", "manifest"])("cleans up a %s failure", async failure => {
  const quantize = custom(async bundle => {
    const path = join(bundle, "model.bin");
    if (failure === "directory") await mkdir(path);
    else if (failure !== "missing") await writeFile(path, failure === "empty" ? "" : "model");
    if (failure === "manifest") await writeFile(join(bundle, "quantization.json"), "forged");
    if (failure === "probe") throw new Error("Inference failed.");
    return { source_bytes: failure === "bad size" ? Infinity : failure === "large" ? 5 : 10 };
  });
  await expect(quantize(source, { output })).rejects.toThrow();
  expect(await readdir(root)).toEqual(["input"]);
});

it.skipIf(process.platform === "win32")("refuses to publish a symlink to the input", async () => {
  await linearModel();
  const quantize = custom(async bundle => {
    await symlink(join(source, "weights.f32"), join(bundle, "model.bin"));
    return { source_bytes: 100 };
  });
  await expect(quantize(source, { output })).rejects.toThrow(/regular/);
  expect(await readdir(root)).toEqual(["input"]);
});

it("refuses publication when an exporter silently skips a requested holdout", async () => {
  const quantize = custom(async bundle => {
    await writeFile(join(bundle, "model.bin"), "model");
    return { source_bytes: 10 };
  });
  await expect(quantize(source, { output, checkHoldout: true })).rejects.toThrow(/holdout/);
  expect(await readdir(root)).toEqual(["input"]);
});

it("preserves a destination created during export", async () => {
  const quantize = custom(async bundle => {
    await writeFile(join(bundle, "model.bin"), "model");
    await mkdir(output);
    return { source_bytes: 10 };
  });
  await expect(quantize(source, { output })).rejects.toThrow(/overwrite/);
  expect(await readdir(output)).toEqual([]);
});
