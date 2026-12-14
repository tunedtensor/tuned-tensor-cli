import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { decisionLabels, type LocalDecisionSpecFile } from "./contracts.js";
import { loadLocalRunInput, validateBehaviorSpec } from "./local-project.js";
import { buildDecisionPythonCommand, runLoggedProcess, withDecisionPythonEnvironment } from "./process-runner.js";

export interface TextSource {
  input: string;
  fields?: string;
  piiModel?: string;
  patternsOnly?: boolean;
}

function columns(value: string) {
  const fields = value.split(",").map(key => key.trim());
  if (fields.some(key => !key) || new Set(fields).size !== fields.length) {
    throw new Error("Expected distinct, nonempty column names.");
  }
  return fields;
}

async function projectRows<T>(mode: "redact" | "prepare" | "predict", options: TextSource & {
  labelField?: string; groupBy?: string;
}): Promise<{ records: T[]; summary: Record<string, unknown> }> {
  if (options.piiModel !== undefined && !options.piiModel.trim()) throw new Error("Provide a local --pii-model directory.");
  if (options.piiModel && options.patternsOnly) throw new Error("Choose either --pii-model or --patterns-only.");
  if (mode === "redact" && !options.piiModel && !options.patternsOnly) {
    throw new Error("Redaction requires --pii-model or --patterns-only.");
  }
  const fields = columns(options.fields ?? "input");
  const groups = options.groupBy === undefined ? [] : columns(options.groupBy);
  const label = options.labelField ?? "output";
  if (mode === "prepare" && (fields.includes(label) || groups.includes(label))) {
    throw new Error("The label column cannot be an input or grouping field.");
  }
  const dir = await mkdtemp(join(tmpdir(), "tt-dataset-"));
  try {
    const result = join(dir, "records.json");
    const launched = buildDecisionPythonCommand("prepare_dataset.py", [
      "--input", options.input, "--result", result, "--mode", mode,
      ...fields.map(field => "--field=" + field),
      ...groups.map(key => "--group-by=" + key),
      ...(mode === "prepare" ? ["--label-field=" + label] : []),
      ...(options.piiModel ? ["--pii-model", options.piiModel] : []),
      ...(options.patternsOnly ? ["--patterns-only"] : []),
    ]);
    const run = await runLoggedProcess({
      command: launched.command, commandArgs: launched.commandArgs, stage: "dataset_preparation",
      env: withDecisionPythonEnvironment({ ...process.env, HF_HUB_OFFLINE: "1" }),
    });
    if (run.exitCode !== 0) {
      throw new Error(run.stderr.split("\n").find(line => line.startsWith("Dataset preparation failed.")) ??
        "Dataset preparation failed. Check the decision runtime and local files.");
    }
    return JSON.parse(await readFile(result, "utf8"));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

export async function predictionRows(source: TextSource) {
  return (await projectRows<{ id: string; input: string }>("predict", source)).records;
}

export async function prepareDataset(mode: "redact" | "prepare", options: TextSource & {
  output: string; spec?: string; labelField?: string; groupBy?: string;
}) {
  const warning = options.piiModel || options.patternsOnly
    ? "Review locally. Automated redaction can miss sensitive content."
    : "No redaction requested. Treat the generated spec as sensitive.";
  const write = async (data: string, summary: Record<string, unknown>) => {
    await writeFile(options.output, data, { mode: 0o600, flag: "wx" });
    return { ...summary, path: options.output, warning };
  };
  if (mode === "redact") {
    const { records, summary } = await projectRows<Record<string, string>>(mode, options);
    return write(records.map(row => JSON.stringify(row)).join("\n") + "\n", summary);
  }
  if (!options.spec) throw new Error("Provide --spec with a decision template.");
  const template = await loadLocalRunInput(options.spec);
  if (template.kind !== "decision-spec") throw new Error("Dataset preparation requires a decision spec.");
  const { records, summary } = await projectRows<LocalDecisionSpecFile["examples"][number]>(mode, options);
  const spec = { ...template.spec, examples: records };
  const validation = validateBehaviorSpec({ ...template, spec });
  if (!validation.valid) throw new Error(validation.errors.join("\n"));
  const counts = Object.fromEntries(decisionLabels(spec.decision).map(label => [
    label, records.filter(row => row.output.trim().toLowerCase() === label.trim().toLowerCase()).length,
  ]));
  return write(JSON.stringify(spec, null, 2) + "\n", { ...summary, labels: counts, warnings: validation.warnings });
}
