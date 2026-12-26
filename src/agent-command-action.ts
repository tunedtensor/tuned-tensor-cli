import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { lstat, readdir, realpath, writeFile } from "node:fs/promises";
import { dirname, join, resolve, sep } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { z } from "zod";
import { COMMAND_CATALOG } from "./command-catalog.js";
import { canonicalWorkspace, fingerprintWorkspace } from "./local-spec-workspace.js";
import type { LocalPipelineCommandRunner } from "./local-pipeline-action.js";
import type { AgentAction } from "./agent-client.js";

// Every path has an explicit policy. New CLI registrations are discoverable
// immediately but cannot acquire execution privileges via discovery.
type Field = "newDir" | "file" | "dir" | "new" | "id" | "value" | "switch";
type Policy = { positional?: Field[]; optional?: boolean; flags?: Record<string, Field>; notice?: string };
// New agent-visible formats require explicit review, separate from CLI registration.
const agentQuantization = z.discriminatedUnion("backend", [
  z.object({ backend: z.literal("onnx"), format: z.literal("onnx-int8") }),
  z.object({ backend: z.literal("gguf"), format: z.enum(["q4_k_m", "q5_k_m", "q8_0"]) }),
]);
const textFlags = { "--fields": "value", "--pii-model": "dir", "--patterns-only": "switch" } as const;
const spec = { positional: ["file" as const], optional: true };
const id = { positional: ["id" as const] };
const pipeline = { "--spec": "file", "--file": "file" } as const;
const maskNotice = "Processes local text. Review for missed identifiers before using the output.";
export const commandPolicies = new Map<string, Policy>([
  ["shell", { notice: "Open another interactive TT terminal. Only the person at the terminal supplies its input." }],
  ["commands", {}], ["commands describe", { positional: ["value"] }],
  ["info", {}], ["status", {}], ["hardware", { flags: { "--quick": "switch" } }],
  ["init", { flags: { "--name": "value", "--engine": "id", "--model": "id", "--output": "new", "--profile": "id" } }],
  ["validate", spec], ["doctor", { ...spec, notice: "Checks the configured host, including any user-owned remote GPU." }],
  ["spec", {}],
  ...["spec view", "spec show", "spec diff", "spec validate", "spec history"].map(path => [path, spec] as [string, Policy]),
  ["pipeline init", { flags: { "--spec": "file", "--file": "new", "--engine": "id" },
    notice: "Adds the canonical pipeline to the spec unless a new recipe file is specified." }],
  ["pipeline migrate", { flags: { "--spec": "file" }, notice: "Migrates the spec and legacy files in place, retaining backups." }],
  ["pipeline validate", { flags: pipeline }],
  ["pipeline plan", { flags: { ...pipeline, "--only": "value", "--skip": "value" } }],
  ["pipeline list", { flags: { "--active": "switch" } }],
  ["pipeline status", { ...id, flags: { "--lines": "value" } }],
  ["pipeline logs", { ...id, flags: { "--lines": "value" } }],
  ["runs list", {}], ["runs get", id], ["runs report", id], ["runs events", id], ["runs audit", id],
  ["runs compare", { positional: ["id", "id"] }],
  ["runs benchmark", { positional: ["dir"], flags: { "--batch-size": "value", "--model": "value",
    "--port": "value", "--predictions": "file", "--save-predictions": "new" } }],
  ["benchmark", { flags: { "--model": "value", "--adapter": "file", "--compare": "switch",
    "--suites": "value", "--benchmarks-dir": "dir", "--no-download": "switch", "--strategy": "value",
    "--min-examples": "value", "--max-examples": "value", "--target-se": "value",
    "--batch-size": "value", "--seed": "value", "--revision": "value", "--output": "new" } }],
  ["models list", {}], ["models get", id], ["models active", {}], ["models verify", id], ["models verify-base", spec],
  ["models quantize", { positional: ["dir"], flags: { "--output": "newDir", "--base": "dir",
    "--tokenizer": "file", "--format": "value", "--check-holdout": "switch" },
    notice: "Writes a separate local model. Decision exports include the saved question. GGUF uses the configured llama.cpp checkout and may load a pinned cached base." }],
  ["models reply", { positional: ["dir"], flags: { "--prompt": "value", "--max-tokens": "value" },
    notice: "Loads a local Muse INT4 checkpoint on the GPU and generates one response." }],
  ["models predict", { positional: ["dir"], flags: { ...textFlags, "--input": "file", "--batch-size": "value",
    "--min-confidence": "value", "--fallback": "value" } }],
  ["datasets redact", { positional: ["file"], flags: { ...textFlags, "--output": "new" }, notice: maskNotice }],
  ["datasets prepare", { positional: ["file"], flags: { ...textFlags, "--output": "new", "--spec": "file",
    "--label-field": "value", "--group-by": "value" }, notice: maskNotice }],
  ["datasets inspect", { positional: ["file"] }], ["datasets verify", spec],
  ["assets list", {}], ["assets path", id], ["assets verify", { ...id, optional: true }],
  ["agent status", {}], ["agent models", { flags: { "--provider": "id", "--all": "switch" } }],
  ["agent configure", { flags: { "--provider": "id", "--model": "id", "--thinking": "id" },
    notice: "Changes the saved agent provider. Future messages and tool results may go to that provider." }],
  ["upgrade", { ...id, optional: true, flags: { "--check": "switch" },
    notice: "Contacts npm and can replace the installed TT package unless --check is set." }],
]);

const token = z.string().min(1).max(512).refine(s => s.trim() === s && !/[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]/.test(s));
export const commandRequestSchema = z.object({
  command: token, args: z.array(token).max(48).default([]), save_as: token.optional(),
}).strict();
const savedSchema = z.object({
  quantization: agentQuantization.optional(),
  request: commandRequestSchema, workspace: z.string(), inputs: z.record(z.string(), z.string()), seal: z.string(),
}).strict();

async function inspectPath(root: string, name: string, kind: "file" | "dir" | "new" | "optional") {
  const parts = name.replaceAll("\\", "/").replace(/^\.\//, "").split("/");
  if (parts.some(part => /^(?:\.git|\.ssh|\.gnupg|\.aws|\.env|__proto__)$/i.test(part) || !part || part === "." || part === ".." || /[:~]/.test(part) || /[. ]$/.test(part))) {
    throw new Error("Use a workspace-relative path without traversal.");
  }
  let path = root;
  for (const [i, part] of parts.entries()) {
    path = join(path, part);
    const last = i === parts.length - 1;
    const info = await lstat(path).catch(error => {
      if (error.code === "ENOENT" && last && (kind === "new" || kind === "optional")) return undefined;
      throw new Error("Cannot inspect this workspace path. Check the complete relative path and file name.", { cause: error });
    });
    if (!info) {
      const parent = await lstat(dirname(path), { bigint: true });
      return "absent:" + parent.dev + ":" + parent.ino;
    }
    if (info.isSymbolicLink() || await realpath(path) !== path) throw new Error("Symlinks are not allowed.");
    if (last && kind === "new") throw new Error("Refusing to overwrite an existing output.");
    if ((last && kind !== "dir") ? !info.isFile() : !info.isDirectory()) throw new Error("Unexpected input type.");
  }
  const hash = createHash("sha256");
  async function digest(file: string): Promise<void> {
    const stat = await lstat(file);
    if (stat.isSymbolicLink()) throw new Error("Symlinks are not allowed in command inputs.");
    hash.update(JSON.stringify([file.slice(path.length), stat.isDirectory(), stat.size]));
    if (stat.isDirectory()) {
      for (const entry of (await readdir(file)).sort()) await digest(join(file, entry));
    } else {
      if (!stat.isFile()) throw new Error("Expected a regular file.");
      for await (const chunk of createReadStream(file)) hash.update(chunk);
    }
  }
  await digest(path);
  return hash.digest("hex");
}

export async function prepareCommand(root: string, raw: unknown) {
  const request = commandRequestSchema.parse(raw);
  const { command, args, save_as } = request;
  const policy = commandPolicies.get(command);
  const entry = COMMAND_CATALOG.find(item => item.path === command);
  if (!entry || !policy) throw new Error("Use the named TT tool for this operation or look up a public command.");
  const resume = !["agent configure", "upgrade", "shell"].includes(command);
  const cwd = await canonicalWorkspace(root);
  const workspace = await fingerprintWorkspace(cwd);
  const inputs: Record<string, string> = Object.create(null);
  const destinations = new Set<string>();
  const check = async (name: string, kind: Field | "optional") => {
    if (name.startsWith("-") || /[;&|`$<>]/.test(name)) throw new Error("Expected a literal TT argument.");
    if (kind === "id") {
      const pattern = command.startsWith("assets ") || command === "init" || command === "agent configure"
        ? /^[\w@][\w.@-]*(?:\/[\w@][\w.@-]*)*$/ : /^[\w@][\w.@-]*$/;
      if (!pattern.test(name) || name.includes("..")) throw new Error("Invalid TT identifier.");
    } else if (kind === "newDir" || kind === "file" || kind === "dir" || kind === "new" || kind === "optional") {
      if (name.includes("\\") && process.platform !== "win32") throw new Error("Use forward slashes.");
      if (kind === "new" || kind === "newDir") {
        if (kind === "new" && !/\.jsonl?$/.test(name)) throw new Error("Choose a new .json or .jsonl file.");
        const destination = resolve(cwd, name).normalize("NFC").toLowerCase();
        if (destinations.has(destination)) throw new Error("Choose distinct files for each output.");
        destinations.add(destination);
      }
      inputs[name] = await inspectPath(cwd, name, kind === "newDir" ? "new" : kind);
      if ((command === "pipeline migrate" || command === "pipeline init") && kind !== "new"
          && !inputs[name].startsWith("absent:") && (await lstat(resolve(cwd, name))).nlink > 1) {
        throw new Error("Cannot edit a hard-linked file.");
      }
    }
  };
  const values = new Map<string, string>();
  const positional: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!;
    if (arg.startsWith("-")) {
      const kind = policy.flags?.[arg];
      if (!kind || values.has(arg)) {
        throw new Error("Unknown, protected or repeated flag. Allowed flags for " + command + " are "
          + (Object.keys(policy.flags ?? {}).join(", ") || "none") + ". Pass JSON result file as top-level save_as outside args.");
      }
      const value = kind === "switch" ? "true" : args[++i];
      if (!value) throw new Error("Missing option value.");
      await check(value, kind);
      values.set(arg, value);
    } else {
      const kind = policy.positional?.[positional.length];
      if (!kind) throw new Error("Unexpected positional argument. Use " + entry.usage + ". Keep comma-separated fields in one value.");
      await check(arg, kind);
      positional.push(arg);
    }
  }
  if (!policy.optional && positional.length !== (policy.positional?.length ?? 0)) throw new Error("Missing positional argument.");
  const required = (flag: string) => { if (!values.has(flag)) throw new Error("Missing " + flag); };
  if (command === "datasets prepare" || command === "datasets redact") required("--output");
  if (command === "datasets prepare") required("--spec");
  if (command === "models quantize") required("--output");
  if (command === "models predict") required("--input");
  if (command === "models reply") required("--prompt");
  if (command === "agent configure") { required("--provider"); required("--model"); }
  if (values.has("--patterns-only") && values.has("--pii-model")) throw new Error("Choose one masking method.");
  if (command === "datasets redact" && !values.has("--pii-model")) required("--patterns-only");
  if (values.has("--fallback")) required("--min-confidence");
  for (const [key, max] of [["--port", 65535], ["--batch-size", 256], ["--max-tokens", 4096], ["--lines", 10000]] as const) {
    const n = Number(values.get(key));
    if (values.has(key) && (!Number.isInteger(n) || n < 1 || n > max)) throw new Error("Invalid " + key);
  }
  const confidence = Number(values.get("--min-confidence"));
  if (values.has("--min-confidence") && !(confidence >= 0 && confidence <= 1)) throw new Error("Invalid confidence.");
  if (command === "runs benchmark") {
    const challenger = values.has("--model");
    if (Number(values.has("--port")) + Number(values.has("--predictions")) !== Number(challenger)
        || (challenger && values.has("--batch-size")) || (values.has("--save-predictions") && !values.has("--port"))) {
      throw new Error("Use --batch-size alone, or --model with either --port or --predictions.");
    }
  }
  if (command === "init" && !values.has("--output")) await check("tunedtensor.json", "new");
  if ((command.startsWith("spec") || command === "validate") && !positional.length) await check("tunedtensor.json", "file");
  const usesSpec = ["doctor", "datasets verify", "models verify-base", "validate"].includes(command);
  if (usesSpec
      || (command.startsWith("runs ") && command !== "runs benchmark")
      || (command.startsWith("models ") && command !== "models predict" && command !== "models quantize" && command !== "models reply")) {
    const file = usesSpec ? positional[0] ?? "tunedtensor.json" : "tunedtensor.json";
    if (!inputs[file]) await check(file, "optional");
    await check(join(dirname(file), "local-runner.json"), "optional");
  }
  if (command.startsWith("pipeline ") && policy.flags?.["--spec"]) {
    const file = values.get("--spec") ?? "tunedtensor.json";
    if (!values.has("--spec")) await check(file, values.has("--file") ? "optional" : "file");
    if (command === "pipeline migrate") {
      for (const legacy of ["local-runner.json", "tunedtensor.pipeline.json"]) await check(join(dirname(file), legacy), "optional");
    }
  }
  if (save_as) {
    if (command === "shell") throw new Error("Interactive commands cannot save JSON.");
    if (!save_as.endsWith(".json")) throw new Error("Choose a new .json file for save_as.");
    await check(save_as, "new");
  }
  let quantization: z.infer<typeof agentQuantization> | undefined;
  if (command === "models quantize") {
    for (const source of [positional[0], values.get("--base")]) {
      if (!source) continue;
      const prefix = resolve(cwd, source).normalize("NFC").toLowerCase() + sep;
      if ([...destinations].some(path => path.startsWith(prefix))) {
        throw new Error("Choose bundle and report paths outside the source directories.");
      }
    }
    const { quantizeModel } = await import("./local-runtime/quantize.js");
    const selection = await quantizeModel.resolve(resolve(cwd, positional[0]!), values.get("--format"));
    const allowed = agentQuantization.safeParse(selection);
    if (!allowed.success) throw new Error("Quantization backend or format is not approved for agent use.");
    quantization = allowed.data;
  }
  const effect = values.has("--port")
    ? "Sends holdout text to the operator of the loopback model server on port " + values.get("--port") + "."
    : policy.notice ?? entry.description;
  const exporter = quantization ? `Export with ${quantization.backend} (${quantization.format}). ` : "";
  const notice = resume
    ? exporter + effect + " After success the agent will resume the request. Each new command needs separate approval."
    : effect;
  const selection = quantization ? { quantization } : {};
  const sealed = [request, workspace, inputs, notice, ...(quantization ? [quantization] : [])];
  const seal = createHash("sha256").update(JSON.stringify(sealed)).digest("hex");
  const data = { request, workspace, inputs: { ...inputs }, seal, ...selection };
  const argv = ["tt", ...command.split(" "), ...args];
  if (quantization && !values.has("--format")) argv.push("--format", quantization.format);
  return { cwd, data, preview: { argv, ...selection, save_as: save_as ?? null, notice, seal,
    continue_after_approval: resume } };
}

export async function validateCommand(root: string, action: AgentAction) {
  const data = savedSchema.parse(action.arguments);
  if (data.workspace !== await fingerprintWorkspace(await canonicalWorkspace(root))) throw new Error("The workspace changed.");
  const prepared = await prepareCommand(root, data.request);
  if (!isDeepStrictEqual(prepared.data, data) || !isDeepStrictEqual(prepared.preview, action.preview)) {
    throw new Error("Command, workspace or reviewed inputs changed. Prepare a new proposal.");
  }
  return prepared;
}

export async function executeCommand(prepared: Awaited<ReturnType<typeof validateCommand>>, runner: LocalPipelineCommandRunner, signal?: AbortSignal) {
  const { cwd, data: { request: { command, save_as }, quantization } } = prepared;
  if (signal?.aborted) throw new Error("Command cancelled.");
  const result = await runner(prepared.preview.argv.slice(1), { cwd, signal, captureJson: command !== "shell" });
  if (result.exitCode !== 0 || result.signal) throw new Error("TT command exited unsuccessfully. Inspect local diagnostics.");
  const output = command === "shell" ? null : JSON.parse(result.stdout ?? "");
  if (quantization && (output?.backend !== quantization.backend || output?.format !== quantization.format)) {
    throw new Error("Quantization result differs from the approved backend or format.");
  }
  if (save_as) {
    if (await inspectPath(cwd, save_as, "new") !== prepared.data.inputs[save_as]) {
      throw new Error("The destination directory changed. Output was not saved.");
    }
    await writeFile(resolve(cwd, save_as), result.stdout!, { flag: "wx", mode: 0o600 });
  }
  const summary = commandSummary(command, output);
  const display = save_as || command === "runs benchmark" ? summary : output;
  const json = JSON.stringify(display, null, 2);
  const local_output = json && json.length > 4000 ? json.slice(0, 4000) + "\n… Output truncated." : json;
  return { command, saved: save_as, summary, local_output };
}

// Never return raw examples, tool diagnostics or arbitrary JSON to a provider.
const number = z.number().optional();
const benchmarkMetrics = z.object({
  accuracy: number, macro_f1: number, changed_vs_pipeline: number,
  performance: z.object({ batch_size: number, p50_ms: number, p95_ms: number, rows_per_second: number.nullable() }).optional(),
}).optional();

function commandSummary(command: string, output: unknown) {
  if (command === "models quantize") {
    const scores = z.object({ accuracy: number, macro_f1: number });
    return z.object({ backend: z.string(), format: z.string(), source_bytes: number,
      model_bytes: number, reduction_percent: number,
      holdout: z.object({ count: number, changed: number, original: scores, quantized: scores }).optional(),
    }).parse(output);
  }
  if (command === "models predict") {
    const predictions = z.array(z.object({ decision: z.string().nullable().optional() })).parse(output);
    return { count: predictions.length, abstained: predictions.filter(item => item.decision === null).length };
  }
  if (command === "datasets redact" || command === "datasets prepare") {
    return z.object({ source_rows: number, retained: number, empty: number, duplicates: number, groups: number.nullable() }).parse(output);
  }
  if (command === "runs benchmark") {
    return z.object({
      count: number, invalid: number, baseline: benchmarkMetrics, candidate: benchmarkMetrics, challenger: benchmarkMetrics,
    }).parse(output);
  }
  return undefined;
}
