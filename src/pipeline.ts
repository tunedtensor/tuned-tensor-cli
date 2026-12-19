import type { AdapterAbliteration, AdapterGameRl, AdapterRl, LocalFoundationSpecFile } from "./local-runtime/contracts.js";
import {
  canonicalJson,
  canonicalFoundationPipeline,
  isFoundationPipeline,
  canonicalPipeline as canonicalPortablePipeline,
  parsePipeline,
  pipelineDocumentSchema,
  type PipelineArtifactReference,
  type PipelineDocumentInput,
  type PipelineStep,
  type PipelineTarget,
  type Pipeline as NormalizedPortablePipeline,
} from "@tuned-tensor/pipeline-contract";
import {
  assertLocalRunInputReady,
  localPathsOverlap,
  validateBehaviorSpec,
  type LocalRunInput,
} from "./local-runtime/local-project.js";

// The portable Pipeline v1 contract lives in `@tuned-tensor/pipeline-contract`.
// This module re-exports it and adds CLI-only execution planning (step
// selection and cross-target artifact transfers).
export {
  PIPELINE_DOCUMENT_VERSION,
  PIPELINE_EVALUATORS,
  PIPELINE_MAX_STEPS,
  PIPELINE_MAX_TRAIN_STEPS,
  PIPELINE_STEP_CAPABILITIES,
  PIPELINE_STEP_USES,
  PIPELINE_TARGETS,
  canonicalFoundationPipeline,
  canonicalJson,
  isFoundationPipeline,
  parsePipeline,
  pipelineDocumentSchema,
  pipelineHash,
} from "@tuned-tensor/pipeline-contract";
export type {
  ComparePipelineStepInput,
  EvaluatePipelineStepInput,
  PipelineArtifactKind,
  PipelineArtifactReference,
  PipelineDocumentInput,
  PipelineStep,
  PipelineStepInput,
  PipelineStepUse,
  PipelineTarget,
  TrainPipelineStepInput,
} from "@tuned-tensor/pipeline-contract";

/** A user-authored Pipeline v1 document, before normalization. */
export type Pipeline = PipelineDocumentInput;
/** A normalized Pipeline v1 document: targets resolved, evaluator defaulted. */
export type NormalizedPipeline = NormalizedPortablePipeline;

export interface ResolvedTransfer {
  from: string;
  from_target: PipelineTarget;
  to_target: PipelineTarget;
}

export type ResolvedPipelineStep = PipelineStep & { transfers: ResolvedTransfer[] };

export interface ExecutionPlan {
  adapter_rl?: AdapterRl;
  adapter_abliteration?: AdapterAbliteration;
  adapter_game_rl?: AdapterGameRl;
  version: 1;
  name?: string;
  steps: ResolvedPipelineStep[];
}

function stepReferences(step: PipelineStep): PipelineArtifactReference[] {
  if (step.uses === "evaluate") return step.with.model === "base" ? [] : [step.with.model];
  if (step.uses === "compare") return [step.with.before, step.with.after];
  if (step.uses === "pretrain") return [step.with.tokenizer];
  if (step.uses === "finetune" || step.uses === "rl") return [step.with.model];
  return [];
}

/** Hyperparameters copied from a foundation `tunedtensor.json` into a Pipeline v1 DAG. */
export interface FoundationPipelineHyperparameters {
  vocab_size: number;
  max_chars: number;
  depth: number;
  pretrain_steps: number;
  finetune_steps: number;
  rl_steps: number;
  batch_size: number;
  sequence_length: number;
  nproc_per_node: number;
}

/** Build the local foundation DAG from spec hyperparameters, including optional RL. */
export function pipelineFromFoundationHyperparameters(
  name: string,
  hp: FoundationPipelineHyperparameters,
): Pipeline {
  const lastTrainId = hp.rl_steps > 0 ? "rl" : "sft";
  const steps: Pipeline["steps"] = [
    {
      id: "tokenize",
      uses: "tokenize",
      target: "local",
      with: { vocabSize: hp.vocab_size, maxChars: hp.max_chars },
    },
    {
      id: "pretrain",
      uses: "pretrain",
      target: "local",
      with: {
        tokenizer: { from: "tokenize.tokenizer" },
        depth: hp.depth,
        steps: hp.pretrain_steps,
        batchSize: hp.batch_size,
        sequenceLength: hp.sequence_length,
        nprocPerNode: hp.nproc_per_node,
      },
    },
    {
      id: "bpb",
      uses: "evaluate",
      target: "local",
      with: { model: { from: "pretrain.model" }, evaluator: "bpb" },
    },
    {
      id: "sft",
      uses: "finetune",
      target: "local",
      with: {
        model: { from: "pretrain.model" },
        steps: hp.finetune_steps,
        batchSize: hp.batch_size,
      },
    },
    {
      id: "chat",
      uses: "evaluate",
      target: "local",
      with: { model: { from: "sft.model" }, evaluator: "chat" },
    },
  ];
  if (hp.rl_steps > 0) {
    steps.push(
      {
        id: "rl",
        uses: "rl",
        target: "local",
        with: { model: { from: "sft.model" }, steps: hp.rl_steps },
      },
      {
        id: "chat_rl",
        uses: "evaluate",
        target: "local",
        with: { model: { from: "rl.model" }, evaluator: "chat" },
      },
    );
  }
  steps.push({
    id: "infer",
    uses: "evaluate",
    target: "local",
    with: { model: { from: `${lastTrainId}.model` }, evaluator: "inference" },
  });
  return {
    version: 1,
    name,
    runtime: { engine: "foundation" },
    steps,
  };
}

function producerId(reference: PipelineArtifactReference): string {
  return reference.from.slice(0, reference.from.lastIndexOf("."));
}

/** Validate an ordered, v1 pipeline without reading, writing, or executing anything. */
export function validatePipeline(pipeline: unknown): string[] {
  const structural = pipelineDocumentSchema.safeParse(pipeline);
  if (!structural.success) {
    return structural.error.issues.map((issue) => {
      const path = issue.path.map(String).join(".");
      return path ? `${path}: ${issue.message}` : issue.message;
    });
  }
  try {
    parsePipeline(pipeline);
    return [];
  } catch (error) {
    return [error instanceof Error ? error.message : String(error)];
  }
}

/** The named compatibility recipe retained by both local and cloud executors. */
export function canonicalPipeline(target: PipelineTarget = "local"): NormalizedPipeline {
  return canonicalPortablePipeline(target);
}

/** One spec-to-recipe path for CLI commands and agent proposals. */
export function pipelineForRunInput(input: LocalRunInput, requested?: unknown): NormalizedPipeline {
  if (input.kind === "request") {
    // Preserve the direct CLI's full run-request compatibility.
    assertLocalRunInputReady(input.request);
  } else {
    const validation = validateBehaviorSpec(input);
    if (!validation.valid) {
      throw new Error(`Invalid behavior spec:\n${validation.errors.join("\n")}`);
    }
  }

  const foundation = input.kind === "foundation-spec";
  const embedded = input.kind === "request" ? undefined : input.spec.pipeline;
  if (embedded && requested !== undefined && canonicalJson(parsePipeline(embedded)) !== canonicalJson(parsePipeline(requested))) {
    throw new Error("Conflicting pipeline settings: update tunedtensor.json.pipeline before running a different recipe.");
  }
  const recipe = requested !== undefined ? requested : embedded ?? (foundation
    ? pipelineFromFoundationHyperparameters(input.spec.name, input.spec.foundation)
    : canonicalPipeline("local"));
  const pipeline = parsePipeline(recipe);
  if (isFoundationPipeline(pipeline) !== foundation) {
    // Decision specs reuse the adapter vocabulary: evaluate, train, compare.
    const recipeEngine = isFoundationPipeline(pipeline) ? "a foundation" : "an adapter";
    const specEngine = foundation ? "a foundation" : input.kind === "decision-spec" ? "a decision" : "an adapter";
    throw new Error(`Pipeline is ${recipeEngine} recipe, but the behavior spec is ${specEngine} spec. Use a matching recipe or omit --file.`);
  }
  if (foundation) assertFoundationSettingsMatch(input.spec.foundation, pipeline);
  return pipeline;
}

/** Resolve a valid pipeline into an ordered plan with explicit cross-target transfers. */
export function createExecutionPlan(pipeline: unknown, selection: { only?: string[]; skip?: string[] } = {}): ExecutionPlan {
  const errors = validatePipeline(pipeline);
  if (errors.length) throw new Error(`Invalid pipeline:\n- ${errors.join("\n- ")}`);
  const normalized = parsePipeline(pipeline);
  const allIds = new Set(normalized.steps.map((step) => step.id));
  for (const id of [...(selection.only ?? []), ...(selection.skip ?? [])]) {
    if (!allIds.has(id)) throw new Error(`Unknown pipeline step: ${id}.`);
  }
  const only = selection.only?.length ? new Set(selection.only) : undefined;
  const skip = new Set(selection.skip ?? []);
  const steps = normalized.steps.filter((step) => (!only || only.has(step.id)) && !skip.has(step.id));
  if (!steps.length) throw new Error("Selection leaves no pipeline steps to run.");
  const retained = new Map(steps.map((step) => [step.id, step]));
  const resolved = steps.map((step): ResolvedPipelineStep => {
    const transfers: ResolvedTransfer[] = [];
    for (const reference of stepReferences(step)) {
      const producer = retained.get(producerId(reference));
      if (!producer) throw new Error(`Step ${step.id} has a dependency on ${producerId(reference)}, which was omitted by --only or --skip.`);
      if (producer.target !== step.target) transfers.push({ from: reference.from, from_target: producer.target, to_target: step.target });
    }
    return { ...step, transfers };
  });
  return { version: 1, ...(normalized.name ? { name: normalized.name } : {}), steps: resolved };
}

/** Pipeline recipes may select stages, but cannot override the behavior spec's training settings. */
export function assertFoundationSettingsMatch(
  hp: FoundationPipelineHyperparameters,
  plan: Pick<NormalizedPipeline, "steps">,
): void {
  const settings: Record<string, Record<string, number>> = {
    tokenize: { vocabSize: hp.vocab_size, maxChars: hp.max_chars },
    pretrain: { depth: hp.depth, steps: hp.pretrain_steps, batchSize: hp.batch_size, sequenceLength: hp.sequence_length, nprocPerNode: hp.nproc_per_node },
    finetune: { steps: hp.finetune_steps, batchSize: hp.batch_size },
    rl: { steps: hp.rl_steps },
  };
  for (const step of plan.steps) {
    const fields = "with" in step ? step.with as Record<string, unknown> : undefined;
    for (const [key, expected] of Object.entries(settings[step.uses] ?? {})) {
      if (fields?.[key] !== undefined && fields[key] !== expected) {
        throw new Error(`Pipeline step ${step.id}.${key} conflicts with the behavior spec. Edit tunedtensor.json and regenerate the recipe, or omit --file.`);
      }
    }
    if (step.uses === "rl" && hp.rl_steps === 0) throw new Error("The behavior spec disables RL; update foundation.rl_steps before adding an RL stage.");
  }
}

/** Check only retained steps. A portable recipe without a spec has no selected local engine. */
export function createRunPlan(
  input: LocalRunInput | undefined,
  pipeline: unknown,
  selection?: { only?: string[]; skip?: string[] },
): ExecutionPlan {
  const plan = createExecutionPlan(pipeline, selection);
  if (input && "request" in input && input.request.hyperparameters.rl && plan.steps.some(step => step.uses === "train")) {
    plan.adapter_rl = input.request.hyperparameters.rl;
  }
  if (input && "request" in input && input.request.hyperparameters.abliteration && plan.steps.some(step => step.uses === "train")) {
    plan.adapter_abliteration = input.request.hyperparameters.abliteration;
  }
  if (input && "request" in input && input.request.hyperparameters.game_rl && plan.steps.some(step => step.uses === "train")) {
    plan.adapter_game_rl = input.request.hyperparameters.game_rl;
  }
  if (input?.kind === "foundation-spec") assertFoundationPlanSupported(input.spec, plan);
  if (input?.kind === "decision-spec") assertDecisionPlanSupported(plan);
  return plan;
}

export function assertDecisionPlanSupported(plan: ExecutionPlan): void {
  for (const step of plan.steps) {
    if (step.uses === "evaluate" && step.with.evaluator !== "behavior") {
      throw new Error(`Decision runner evaluates with the behavior evaluator; step ${step.id} uses ${step.with.evaluator}.`);
    }
    if (!["train", "evaluate", "compare"].includes(step.uses)) {
      throw new Error(`Decision runner does not implement ${step.uses} (step ${step.id}).`);
    }
  }
}

export const FOUNDATION_OPERATIONS = ["tokenize", "pretrain", "finetune", "rl", "evaluate"] as const;

export function assertFoundationPlanSupported(
  spec: LocalFoundationSpecFile,
  plan: ExecutionPlan,
): void {
  const supported = new Set<string>(FOUNDATION_OPERATIONS);
  const unsupported = plan.steps.find((step) => !supported.has(step.uses));
  if (unsupported) {
    throw new Error(
      `Foundation runner does not implement ${unsupported.uses} (step ${unsupported.id}).`,
    );
  }
  if (
    spec.foundation.corpus_path
    && spec.foundation.validation_path
    && localPathsOverlap(spec.foundation.corpus_path, spec.foundation.validation_path)
  ) {
    throw new Error(
      "Foundation training and validation paths overlap; use disjoint corpora for held-out evaluation.",
    );
  }
  if (plan.steps.some((step) => step.uses === "rl")) {
    const invalidReward = spec.examples.findIndex(
      (example) => !/-?\d+(?:\.\d+)?/.test(example.output.replaceAll(",", "")),
    );
    if (invalidReward >= 0) {
      throw new Error(
        `Foundation RL requires a numeric expected output for every example; examples[${invalidReward}].output has none.`,
      );
    }
  }
  for (const step of plan.steps) {
    if (step.uses !== "pretrain") continue;
    const processCount = step.with.nprocPerNode ?? spec.foundation.nproc_per_node;
    if (processCount !== 1) {
      throw new Error(
        `Foundation nproc_per_node is ${processCount}; only 1 is supported by the current single-process runtime.`,
      );
    }
  }
}
