import { mkdir, mkdtemp, readFile, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { sha256File } from "../local-runtime/audit.js";
import * as preparation from "../local-runtime/dataset-preparation.js";
import { decisionBackends, predictDecision } from "../local-runtime/decision-inference.js";
import { createDecisionPredictor } from "../local-runtime/decision-prediction.js";
import { bundleManifest, decisionOnnx, foundationOnnx, textGguf, verifyBundle, type BundleLayout } from "../local-runtime/model-bundle.js";
import { createQuantizer } from "../local-runtime/quantization.js";
import { quantizationBackends, verifyQuantizedModel } from "../local-runtime/quantize.js";
import { linearPredictor, linearQuantizer } from "./fixtures/linear-quantizer.js";

let root: string, dir: string;
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "tt-portable-"));
  dir = join(root, "bundle");
});
afterEach(async () => {
  vi.restoreAllMocks();
  await rm(root, { recursive: true, force: true });
});

async function fixture(layout: BundleLayout, overrides: Record<string, unknown> = {}) {
  await mkdir(dir);
  const hashes: Record<string, string> = {};
  for (const name of [layout.file, ...(layout.support ?? [])]) {
    const path = join(dir, name);
    if (name.startsWith("tokenizer/")) await mkdir(join(dir, "tokenizer"), { recursive: true });
    await writeFile(path, "abc");
    hashes[name] = await sha256File(path);
  }
  const sha256 = hashes[layout.file];
  delete hashes[layout.file];
  await writeFile(join(dir, bundleManifest), JSON.stringify({
    schema_version: 1, backend: "another-writer", kind: layout.kind, format: layout.formats[0],
    file: layout.file, model_bytes: 3, sha256, support_sha256: hashes, ...overrides,
  }));
}

it("exports, verifies and predicts with a third format using just the two registrations", async () => {
  const writers = [...quantizationBackends, linearQuantizer];
  const quantize = createQuantizer(writers);
  const predict = createDecisionPredictor([...decisionBackends, linearPredictor]);
  const source = join(root, "source");
  await mkdir(source);
  const data = Buffer.alloc(16);
  [-127, -0.75, 0, 100.25].forEach((w, i) => data.writeFloatLE(w, i * 4));
  await writeFile(join(source, "weights.f32"), data);
  const report = await quantize(source, { format: "linear-int8", output: dir });
  expect(report).toMatchObject({ schema_version: 1, backend: "linear", kind: "decision", format: "linear-int8" });
  await expect(verifyBundle(dir, writers.flatMap(b => b.layouts))).resolves.toMatchObject({ ok: true });
  const rows = vi.spyOn(preparation, "predictionRows").mockResolvedValue([
    { id: "a", input: "1 0 0 0" }, { id: "b", input: "0 0 0 1" },
  ]);
  const input = { input: "messages.jsonl" };
  await expect(predictDecision(input, dir, 2)).rejects.toThrow(/Unsupported decision bundle/);
  expect(rows).not.toHaveBeenCalled();
  expect((await predict(input, dir, 2)).map(p => p.prediction)).toEqual(["false", "true"]);
  await writeFile(join(dir, "linear.bin"), Buffer.alloc(8));
  await expect(predict(input, dir, 2)).rejects.toThrow(/do not match/);
  expect(rows).toHaveBeenCalledOnce();
});

it.each([decisionOnnx, foundationOnnx, textGguf])("checks every required $kind file and accepts complete legacy bundles", async layout => {
  await fixture(layout, { schema_version: undefined, backend: undefined });
  await expect(verifyQuantizedModel(dir)).resolves.toMatchObject({ ok: true, schema_version: null });
  for (const name of [layout.file, ...(layout.support ?? [])]) {
    const path = join(dir, name);
    const original = await readFile(path);
    await writeFile(path, "xyz");
    await expect(verifyQuantizedModel(dir)).rejects.toThrow(name);
    await rm(path);
    await expect(verifyQuantizedModel(dir)).rejects.toThrow(name);
    await writeFile(path, original);
  }
});

it.each([decisionOnnx, foundationOnnx])("reports legacy $kind support files without checksums as unverified", async layout => {
  await fixture(layout, { schema_version: undefined, backend: undefined, support_sha256: undefined });
  await expect(verifyQuantizedModel(dir)).resolves.toMatchObject({
    ok: false, integrity: "partial", schema_version: null, unverified_files: layout.support,
  });
  if (layout.kind === "decision") {
    await expect(predictDecision({ input: "unused" }, dir, 1)).rejects.toThrow(/Unverified/);
  }
});

it.each([
  { schema_version: 2 }, { backend: undefined }, { schema_version: undefined },
  { support_sha256: undefined }, { support_sha256: {} }, { file: "../outside" },
  { format: "future" }, { model_bytes: 4 }, { sha256: "f".repeat(64) },
])("rejects malformed or incompatible manifests before loading inputs %j", async override => {
  await fixture(decisionOnnx, override);
  const inputs = vi.spyOn(preparation, "predictionRows");
  await expect(verifyQuantizedModel(dir)).rejects.toThrow();
  await expect(predictDecision({ input: "unused" }, dir, 1)).rejects.toThrow();
  expect(inputs).not.toHaveBeenCalled();
});

it("rejects text GGUF for decision prediction without loading input data", async () => {
  await fixture(textGguf);
  await expect(predictDecision({ input: "unused" }, dir, 1)).rejects.toThrow(/decision bundle/);
});

it.skipIf(process.platform === "win32").each(["model.onnx", "tokenizer", "question.json", bundleManifest])(
  "refuses links in place of %s even with identical bytes", async name => {
    await fixture(decisionOnnx);
    const path = join(dir, name);
    const target = join(root, "outside");
    await rename(path, target);
    await symlink(target, path);
    await expect(verifyQuantizedModel(dir)).rejects.toThrow(/regular file|directory/);
  });
