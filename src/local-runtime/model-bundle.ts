import { lstat, readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { z } from "zod";
import { sha256File } from "./audit.js";

/** Only registered layouts supply paths. A manifest can identify a layout, never direct a read. */
export interface BundleLayout {
  readonly kind: string;
  readonly formats: readonly string[];
  readonly file: string;
  readonly support?: readonly string[];
}

export const decisionOnnx: BundleLayout = {
  kind: "decision", formats: ["onnx-int8"], file: "model.onnx",
  support: ["question.json", "rl_agent_config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"],
};
export const foundationOnnx: BundleLayout = {
  kind: "foundation", formats: ["onnx-int8"], file: "model.onnx", support: ["config.json", "tokenizer.json"],
};
export const textGguf: BundleLayout = {
  kind: "gguf", formats: ["q4_k_m", "q5_k_m", "q8_0"], file: "model.gguf",
};

export const bundleManifest = "quantization.json";
const digest = z.string().regex(/^[a-f0-9]{64}$/);
const manifestSchema = z.object({
  schema_version: z.literal(1).optional(),
  backend: z.string().min(1).optional(),
  kind: z.string(), format: z.string(), file: z.string(),
  model_bytes: z.number().int().positive(), sha256: digest,
  support_sha256: z.record(z.string(), digest).optional(),
});

export function bundleLayout(layouts: readonly BundleLayout[], kind: string, format: string) {
  const matches = [...new Set(layouts)].filter(layout => layout.kind === kind && layout.formats.includes(format));
  if (matches.length !== 1) throw new Error("Unsupported or ambiguous model bundle kind and format.");
  const layout = matches[0]!;
  const names = [layout.file, ...(layout.support ?? [])];
  if (!kind.trim() || new Set(names).size !== names.length || names.some(name =>
    name.toLowerCase() === bundleManifest || name.split("/").some(part => !/^[\w-][\w.-]*$/.test(part)))) {
    throw new Error("Invalid quantization export plan for " + format + ".");
  }
  return layout;
}

async function regularFile(dir: string, name: string) {
  const info = await lstat(join(dir, name)).catch(error => {
    if (error.code !== "ENOENT") throw error;
    throw new Error("Missing bundle file " + name + ".");
  });
  if (!info.isFile() || !info.size) throw new Error("Expected a nonempty regular file for " + name + ".");
  return info;
}

/** Check each directory before descending. Never follow a symlink, including a tokenizer directory. */
export async function inspectBundle(dir: string, layout: BundleLayout, published: boolean) {
  const expected = new Set([layout.file, ...(layout.support ?? []), ...(published ? [bundleManifest] : [])]);
  const folders = new Set([""]);
  for (const name of expected) {
    const parts = name.split("/");
    for (let i = 1; i < parts.length; i++) folders.add(parts.slice(0, i).join("/"));
  }
  for (const folder of folders) {
    if (!(await lstat(join(dir, folder))).isDirectory()) throw new Error("Invalid bundle directory " + folder + ".");
    for (const entry of await readdir(join(dir, folder))) {
      const name = folder ? folder + "/" + entry : entry;
      if (!expected.has(name) && !folders.has(name)) throw new Error("Unexpected file in model bundle: " + name);
    }
  }
  const model = await regularFile(dir, layout.file);
  const support = await Promise.all((layout.support ?? []).map(async name => {
    await regularFile(dir, name);
    return [name, await sha256File(join(dir, name))] as const;
  }));
  return {
    model_bytes: model.size, sha256: await sha256File(join(dir, layout.file)),
    ...(support.length ? { support_sha256: Object.fromEntries(support) } : {}),
  };
}

export async function readBundleManifest(dir: string) {
  if (!(await lstat(dir)).isDirectory()) throw new Error("Expected a model bundle directory without symlinks.");
  await regularFile(dir, bundleManifest);
  const parsed = manifestSchema.safeParse(JSON.parse(await readFile(join(dir, bundleManifest), "utf8")));
  if (!parsed.success) throw new Error("Invalid or unsupported quantization.json manifest version or fields.");
  const { schema_version, backend } = parsed.data;
  if ((schema_version === undefined) !== (backend === undefined)) throw new Error("Incomplete bundle version or backend.");
  return parsed.data;
}

export async function verifyBundle(dir: string, layouts: readonly BundleLayout[], manifest?: z.infer<typeof manifestSchema>) {
  const { schema_version, backend, kind, format, file, model_bytes, sha256, support_sha256 } =
    manifest ?? await readBundleManifest(dir);
  const layout = bundleLayout(layouts, kind, format);
  if (layout.file !== file) throw new Error("Unexpected model filename in quantization.json.");
  const actual = await inspectBundle(dir, layout, true);
  const unverified: string[] = [];
  if (actual.model_bytes !== model_bytes || actual.sha256 !== sha256) {
    throw new Error(file + " contents do not match quantization.json.");
  }
  for (const name of layout.support ?? []) {
    if (!schema_version && !support_sha256) unverified.push(name);
    else if (support_sha256?.[name] !== actual.support_sha256?.[name]) {
      throw new Error(name + " contents do not match quantization.json.");
    }
  }
  if (Object.keys(support_sha256 ?? {}).some(name => !layout.support?.includes(name))) {
    throw new Error("Unexpected support file in quantization.json.");
  }
  return {
    ok: !unverified.length, integrity: unverified.length ? "partial" : "verified",
    schema_version: schema_version ?? null, backend: backend ?? null, kind, format, file, model_bytes, sha256,
    unverified_files: unverified,
  };
}
