import { createHash, randomUUID } from "node:crypto";
import { readFile, stat, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, relative, resolve, sep } from "node:path";
import { homedir } from "node:os";
import { mkdir } from "node:fs/promises";
import {
  DEFAULT_ARTIFACT_ROOT,
  DEFAULT_PROJECT_STORE_ROOT,
} from "../paths.js";
import {
  decisionLabels,
  adapterAbliterationError,
  adapterRlError,
  fineTuneRunRequestSchema,
  isDecisionSpecFile,
  isFoundationSpecFile,
  localAdapterSpecFileSchema,
  localBehaviorSpecFileSchema,
  localDecisionSpecFileSchema,
  localFoundationSpecFileSchema,
  type FineTuneRunRequest,
  type LocalAdapterSpecFile,
  type LocalBehaviorSpecFile,
  type LocalDecisionSpecFile,
  type LocalFoundationSpecFile,
} from "./contracts.js";
import { buildSystemMessage } from "./dataset.js";
import { DEFAULT_DECISION_MODEL } from "./decision-models.js";
import { checkConstraints } from "../eval/rules.js";

export const DEFAULT_LOCAL_SPEC_PATH = "tunedtensor.json";

export interface CreateLocalSpecArgs {
  name: string;
  baseModel?: string;
  engine?: "adapter" | "foundation" | "decision";
  outputPath: string;
  force?: boolean;
}

export type LocalRunnerProfile = "spark";

export interface CreateLocalRunnerConfigArgs {
  outputPath: string;
  profile: LocalRunnerProfile;
  force?: boolean;
}

export interface RunRequestFromSpecOptions {
  runId?: string;
}

export type LocalRunInput =
  | { kind: "request"; path: string; request: FineTuneRunRequest }
  | { kind: "spec"; path: string; request: FineTuneRunRequest; spec: LocalAdapterSpecFile }
  | { kind: "foundation-spec"; path: string; spec: LocalFoundationSpecFile }
  | { kind: "decision-spec"; path: string; spec: LocalDecisionSpecFile };

function resolveLocalReference(value: unknown, baseDirectory: string): unknown {
  if (typeof value !== "string" || !value || isAbsolute(value) || /^[a-z][a-z0-9+.-]*:/i.test(value)) {
    return value;
  }
  if (value === "~") return homedir();
  if (value.startsWith("~/")) return resolve(homedir(), value.slice(2));
  return resolve(baseDirectory, value);
}

export function localPathsOverlap(left: string, right: string): boolean {
  const contains = (parent: string, candidate: string): boolean => {
    const relation = relative(resolve(parent), resolve(candidate));
    return relation === ""
      || (!isAbsolute(relation) && relation !== ".." && !relation.startsWith(`..${sep}`));
  };
  return contains(left, right) || contains(right, left);
}

/** Resolve dataset paths relative to the spec/request file itself. */
export function resolveLocalRunInputPaths(raw: unknown, inputPath: string): unknown {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return raw;
  const baseDirectory = dirname(resolve(inputPath));
  const value = structuredClone(raw) as Record<string, unknown>;
  const dataset = value.dataset_prebuilt;
  if (dataset && typeof dataset === "object" && !Array.isArray(dataset)) {
    const fields = dataset as Record<string, unknown>;
    // Hugging Face split paths name files inside the dataset repo; they are
    // resolved against the cached snapshot, not the spec directory.
    if (fields.huggingface === undefined) for (const key of ["training", "validation", "test"] as const) {
      if (fields[key] !== undefined) fields[key] = resolveLocalReference(fields[key], baseDirectory);
    }
  }
  const runtime = value.runtime as Record<string, unknown> | undefined;
  if (runtime && typeof runtime === "object") {
    for (const key of ["artifactRoot", "storeRoot"]) if (runtime[key] !== undefined) runtime[key] = resolveLocalReference(runtime[key], baseDirectory);
    const gpu = runtime.gpu as Record<string, unknown> | undefined;
    if (gpu?.identityFile !== undefined) gpu.identityFile = resolveLocalReference(gpu.identityFile, baseDirectory);
    const paths = runtime.paths as Record<string, unknown> | undefined;
    if (paths && typeof paths === "object") for (const key of ["baseModel", "modelCache"]) if (paths[key] !== undefined) paths[key] = resolveLocalReference(paths[key], baseDirectory);
  }
  const regression = (value.evaluation as { generalRegression?: Record<string, unknown> } | undefined)?.generalRegression;
  if (regression?.dataset !== undefined) regression.dataset = resolveLocalReference(regression.dataset, baseDirectory);
  const benchmarks = (value.evaluation as { benchmarks?: Record<string, unknown> } | undefined)?.benchmarks;
  if (benchmarks?.benchmarksDir !== undefined) {
    benchmarks.benchmarksDir = resolveLocalReference(benchmarks.benchmarksDir, baseDirectory);
  }
  const abliteration = (value.hyperparameters as { abliteration?: Record<string, unknown> } | undefined)?.abliteration;
  if (abliteration?.harmless_dataset !== undefined) {
    abliteration.harmless_dataset = resolveLocalReference(abliteration.harmless_dataset, baseDirectory);
  }
  const foundation = value.foundation;
  if (foundation && typeof foundation === "object" && !Array.isArray(foundation)) {
    const fields = foundation as Record<string, unknown>;
    for (const key of ["corpus_path", "validation_path", "checkpoint_backup_dir"] as const) {
      if (fields[key] !== undefined) fields[key] = resolveLocalReference(fields[key], baseDirectory);
    }
  }
  return value;
}

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

export async function initLocalSpecFile(args: CreateLocalSpecArgs): Promise<LocalBehaviorSpecFile> {
  if (!args.force && await exists(args.outputPath)) {
    throw new Error(`Refusing to overwrite existing file: ${args.outputPath}`);
  }
  if (args.engine === "foundation") {
    const spec = localFoundationSpecFileSchema.parse({
      engine: "foundation",
      id: randomUUID(),
      name: args.name,
      description: "From-scratch tokenizer, pretrain, chat SFT, and eval.",
      system_prompt: "You are a helpful assistant.",
      guidelines: [
        "Answer the user request directly.",
      ],
      constraints: [],
      examples: [
        {
          input: "Replace this with representative chat input.",
          output: "Replace this with the expected assistant reply.",
        },
        {
          input: "Replace this with a different chat input.",
          output: "Replace this with the expected assistant reply.",
        },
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
    });
    await mkdir(dirname(args.outputPath), { recursive: true });
    await writeFile(args.outputPath, `${JSON.stringify(spec, null, 2)}\n`, "utf8");
    return spec;
  }

  if (args.engine === "decision") {
    const spec = localDecisionSpecFileSchema.parse({
      engine: "decision",
      id: randomUUID(),
      name: args.name,
      description: "Typed decision model: one labelled answer per input.",
      system_prompt: "Describe the decision this local model should make.",
      guidelines: [],
      constraints: [],
      base_model: args.baseModel ?? DEFAULT_DECISION_MODEL,
      decision: {
        type: "choice",
        criteria: {
          first_label: "Replace this with what the first label means.",
          second_label: "Replace this with what the second label means.",
        },
      },
      examples: [
        { input: "Replace this with a representative input.", output: "first_label" },
        { input: "Replace this with a different input.", output: "second_label" },
      ],
      hyperparameters: { n_epochs: 3 },
    });
    await mkdir(dirname(args.outputPath), { recursive: true });
    await writeFile(args.outputPath, `${JSON.stringify(spec, null, 2)}\n`, "utf8");
    return spec;
  }

  if (!args.baseModel) {
    throw new Error("Adapter specs require --model.");
  }
  const spec = localAdapterSpecFileSchema.parse({
    id: randomUUID(),
    name: args.name,
    description: "",
    system_prompt: "Describe the behavior this local model should learn.",
    guidelines: [
      "Return concise, task-specific answers.",
    ],
    constraints: [],
    base_model: args.baseModel,
    examples: [
      {
        input: "Replace this with representative training input.",
        output: "Replace this with the expected training output.",
      },
      {
        input: "Replace this with a different validation input.",
        output: "Replace this with the expected validation output.",
      },
    ],
    hyperparameters: {
      n_epochs: 1,
    },
  });
  await mkdir(dirname(args.outputPath), { recursive: true });
  await writeFile(args.outputPath, `${JSON.stringify(spec, null, 2)}\n`, "utf8");
  return spec;
}

export async function initLocalRunnerConfigFile(args: CreateLocalRunnerConfigArgs): Promise<Record<string, unknown>> {
  if (!args.force && await exists(args.outputPath)) {
    throw new Error(`Refusing to overwrite existing file: ${args.outputPath}`);
  }
  const config = {
    artifactRoot: DEFAULT_ARTIFACT_ROOT,
    storeRoot: DEFAULT_PROJECT_STORE_ROOT,
    evaluation: {
      inference: {
        device: "cuda",
      },
      scoring: {
        mode: "exact_match",
      },
      timeoutMs: 1_800_000,
    },
  } satisfies Record<string, unknown>;
  await mkdir(dirname(args.outputPath), { recursive: true });
  await writeFile(args.outputPath, `${JSON.stringify(config, null, 2)}\n`, "utf8");
  return config;
}

function placeholderIssues(
  systemPrompt: string,
  examples: Array<{ input: string; output: string }>,
): string[] {
  const issues: string[] = [];
  if (/describe the (behavior|decision) this local model should (learn|make)/i.test(systemPrompt)) {
    issues.push("system_prompt still contains the generated placeholder");
  }
  examples.forEach((example, index) => {
    if (/replace this with/i.test(example.input) || /replace this with/i.test(example.output)) {
      issues.push(`examples[${index}] still contains generated placeholder text`);
    }
  });
  return issues;
}

export function generatedPlaceholderIssues(request: FineTuneRunRequest): string[] {
  return placeholderIssues(request.spec_snapshot.system_prompt, request.spec_snapshot.examples);
}

export function assertLocalRunInputReady(request: FineTuneRunRequest): void {
  const issues = generatedPlaceholderIssues(request);
  if (issues.length > 0) {
    throw new Error(`Edit the generated behavior spec before training: ${issues.join("; ")}.`);
  }
}

export function foundationPlaceholderIssues(spec: LocalFoundationSpecFile): string[] {
  return placeholderIssues(spec.system_prompt, spec.examples);
}

export function decisionPlaceholderIssues(spec: LocalDecisionSpecFile): string[] {
  const issues = placeholderIssues(spec.system_prompt, spec.examples);
  const descriptions = spec.decision.type === "noul"
    ? Object.values(spec.decision.criteria ?? {})
    : Object.values(spec.decision.criteria);
  if (descriptions.some((value) => /replace this with/i.test(value ?? ""))) {
    issues.push("decision.criteria still contains generated placeholder text");
  }
  return issues;
}

export function assertFoundationSpecReady(spec: LocalFoundationSpecFile): void {
  const issues = foundationPlaceholderIssues(spec);
  if (issues.length > 0) {
    throw new Error(`Edit the generated foundation spec before training: ${issues.join("; ")}.`);
  }
}

export function runRequestFromLocalSpec(
  spec: LocalBehaviorSpecFile,
  options: RunRequestFromSpecOptions = {},
): FineTuneRunRequest {
  if (isFoundationSpecFile(spec) || isDecisionSpecFile(spec)) {
    throw new Error(
      `${isFoundationSpecFile(spec) ? "Foundation" : "Decision"} specs cannot be converted into a LoRA run request. Use \`tt pipeline run --spec\`.`,
    );
  }
  const {
    id,
    engine: _engine,
    evaluation: _evaluation,
    runtime: _runtime,
    pipeline: _pipeline,
    hyperparameters,
    dataset_prebuilt: datasetPrebuilt,
    ...specSnapshot
  } = spec;
  const behaviorSpecId = id ?? deterministicBehaviorSpecId(specSnapshot);
  return fineTuneRunRequestSchema.parse({
    run_id: options.runId ?? randomUUID(),
    user_id: "local-user",
    behavior_spec_id: behaviorSpecId,
    run_number: 1,
    spec_snapshot: specSnapshot,
    hyperparameters,
    dataset_prebuilt: datasetPrebuilt,
  });
}

function deterministicBehaviorSpecId(spec: FineTuneRunRequest["spec_snapshot"]): string {
  const namespace = Buffer.from("9f783f01340457bea061942004259253", "hex");
  const digest = createHash("sha1")
    .update(namespace)
    .update(JSON.stringify(spec))
    .digest()
    .subarray(0, 16);
  digest[6] = (digest[6]! & 0x0f) | 0x50;
  digest[8] = (digest[8]! & 0x3f) | 0x80;
  const hex = digest.toString("hex");
  return [
    hex.slice(0, 8),
    hex.slice(8, 12),
    hex.slice(12, 16),
    hex.slice(16, 20),
    hex.slice(20),
  ].join("-");
}

export function parseLocalRunInput(
  rawInput: unknown,
  path: string,
  options: RunRequestFromSpecOptions = {},
): LocalRunInput {
  const raw = resolveLocalRunInputPaths(rawInput, path);
  const request = fineTuneRunRequestSchema.safeParse(raw);
  if (request.success) {
    return { kind: "request", path, request: request.data };
  }
  const spec = localBehaviorSpecFileSchema.parse(raw);
  if (isFoundationSpecFile(spec)) {
    return { kind: "foundation-spec", path, spec };
  }
  if (isDecisionSpecFile(spec)) {
    return { kind: "decision-spec", path, spec };
  }
  return {
    kind: "spec",
    path,
    spec,
    request: runRequestFromLocalSpec(spec, options),
  };
}

export async function loadLocalRunInput(
  path: string,
  options: RunRequestFromSpecOptions = {},
): Promise<LocalRunInput> {
  return parseLocalRunInput(
    JSON.parse(await readFile(path, "utf8")) as unknown,
    path,
    options,
  );
}

export function specHash(source: string | Buffer): string {
  return createHash("sha256").update(source).digest("hex");
}

export interface SpecValidation {
  valid: boolean;
  errors: string[];
  warnings: string[];
}

/** Business rules shared by spec review, edits, planning and execution. */
export function validateBehaviorSpec(input: LocalRunInput): SpecValidation {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (input.kind === "request") {
    return { valid: false, errors: ["Use a behavior spec, not a run request."], warnings };
  }

  const { spec } = input;
  const placeholders = input.kind === "foundation-spec"
    ? foundationPlaceholderIssues(input.spec)
    : input.kind === "decision-spec"
      ? decisionPlaceholderIssues(input.spec)
      : generatedPlaceholderIssues(input.request);
  if (placeholders.length) {
    errors.push(`Edit the generated behavior spec before training: ${placeholders.join("; ")}.`);
  }
  if (input.kind === "foundation-spec") {
    if (input.spec.foundation.nproc_per_node !== 1) {
      errors.push("Foundation nproc_per_node must be 1 for this runtime.");
    }
    const nonNumericOutput = spec.examples.some(example =>
      !/-?\d+(?:\.\d+)?/.test(example.output.replaceAll(",", "")),
    );
    if (input.spec.foundation.rl_steps > 0 && nonNumericOutput) {
      errors.push("Foundation RL requires numeric expected outputs in every example.");
    }
  }
  if (input.kind === "decision-spec") {
    const groups = input.spec.examples.map((row) => row.group);
    if (groups.some(Boolean) && (groups.includes(undefined) || new Set(groups).size < 2)) {
      errors.push("Grouped decision examples require a group on every row and at least two distinct groups.");
    }
    const labels = decisionLabels(input.spec.decision);
    const normalized = new Map(labels.map((label) => [label.trim().toLowerCase(), label]));
    if (normalized.size !== labels.length) {
      errors.push("decision labels must stay distinct ignoring case and surrounding spaces.");
    }
    const counts = new Map<string, number>();
    for (const [index, example] of spec.examples.entries()) {
      const label = normalized.get(example.output.trim().toLowerCase());
      if (!label) {
        errors.push(`examples[${index}].output must be one of the decision labels: ${labels.join(", ")}.`);
      } else {
        counts.set(label, (counts.get(label) ?? 0) + 1);
      }
    }
    const missing = labels.filter((label) => !counts.has(label));
    if (missing.length && spec.examples.length) {
      warnings.push(`No examples use decision label(s) ${missing.join(", ")}; the tuned model learns those only from their descriptions.`);
    }
    if (buildSystemMessage(spec).length > 600) {
      warnings.push("The compiled decision instruction exceeds 600 characters; the decision model reads about 190 tokens of instruction and options, so later text may be truncated.");
    }
  }
  for (const key of ["name", "system_prompt"] as const) {
    if (!spec[key].trim()) errors.push(`${key} must not be blank.`);
  }
  if (spec.examples.length < 2 && !(input.kind === "spec" && input.spec.dataset_prebuilt)) {
    errors.push("Add at least two examples for training and evaluation.");
  }
  if (input.kind === "spec" && input.spec.hyperparameters?.rl) {
    const error = adapterRlError(input.spec.hyperparameters, !!input.spec.runtime?.gpu,
      input.spec.dataset_prebuilt ? [] : spec.examples);
    if (error) errors.push(error);
  }
  if (input.kind === "spec" && input.spec.hyperparameters?.abliteration) {
    const error = adapterAbliterationError(input.spec.hyperparameters, !!input.spec.runtime?.gpu);
    if (error) errors.push(error);
  }
  const seen = new Set<string>();
  for (const [index, example] of spec.examples.entries()) {
    if (!example.input.trim() || !example.output.trim()) {
      errors.push(`examples[${index}] input and output must not be blank.`);
    }
    const key = example.input.trim();
    if (seen.has(key)) {
      errors.push(`examples[${index}] repeats an input; use distinct examples to avoid conflicting labels or train/eval overlap.`);
    }
    seen.add(key);
  }
  for (const [index, example] of spec.examples.entries()) {
    for (const result of checkConstraints(example.output, spec.constraints ?? [])) {
      if (!result.passed) warnings.push(`examples[${index}] may violate ${result.assertion} (${result.message})`);
    }
  }
  if (!spec.guidelines.length) {
    warnings.push("Add guidelines to make expected behavior explicit.");
  }
  if (spec.examples.length < 10 && !(input.kind === "spec" && input.spec.dataset_prebuilt)) {
    warnings.push("This is a small example set; passing validation does not establish model quality.");
  }
  return { valid: errors.length === 0, errors, warnings };
}
