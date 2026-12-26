import { taskQualityPolicySchema, taskQualityGateSchema } from "./task-quality.js";
import { z } from "zod";
import { pipelineDocumentSchema, isFoundationPipeline, parsePipeline } from "../pipeline-contract.js";
import { DEFAULT_ARTIFACT_ROOT } from "../paths.js";
import { canonicalizeTrainingModel, isCertifiedTrainingModel, uncertifiedRevisionError } from "./model-registry.js";
import { DECISION_MODELS, canonicalizeDecisionModel, isDecisionModel } from "./decision-models.js";

/**
 * The local adapter training contract uses text supervised
 * fine-tuning with a LoRA adapter. Additional methods should only be added
 * after they have their own end-to-end CUDA acceptance test.
 */
export const datasetFormatSchema = z.literal("chat_jsonl");
export const baseModelRevisionSchema = z.string()
  .regex(/^[0-9a-f]{40}$/i, "base_model_revision must be a 40-character Hugging Face commit SHA")
  .transform((value) => value.toLowerCase());

export const behaviorSpecExampleSchema = z.object({
  input: z.string().min(1),
  output: z.string().min(1),
}).strict();

/**
 * Engine-neutral behavior contract shared by adapter and foundation specs.
 * Both runtimes must compile these fields into the same model instruction.
 */
export const behaviorSpecSchema = z.object({
  name: z.string().min(1),
  description: z.string().default(""),
  system_prompt: z.string().default(""),
  guidelines: z.array(z.string()).default([]),
  examples: z.array(behaviorSpecExampleSchema).default([]),
  constraints: z.array(z.string()).default([]),
}).strict();

export const specSnapshotSchema = behaviorSpecSchema.extend({
  base_model: z.string().transform((value) => canonicalizeTrainingModel(value)),
});

export const foundationHyperparametersSchema = z.object({
  vocab_size: z.number().int().min(64).max(65_536).default(256),
  max_chars: z.number().int().min(1_000).max(1_000_000_000_000).default(20_000),
  depth: z.number().int().min(1).max(64).default(2),
  pretrain_steps: z.number().int().min(1).max(10_000_000).default(2),
  finetune_steps: z.number().int().min(1).max(10_000_000).default(2),
  rl_steps: z.number().int().min(0).max(10_000_000).default(0),
  batch_size: z.number().int().min(1).max(1024).default(2),
  sequence_length: z.number().int().min(16).max(8192).default(64),
  nproc_per_node: z.number().int().min(1).max(16).default(1),
  corpus_path: z.string().min(1).optional(),
  tokenizer_max_chars: z.number().int().min(1_000).max(1_000_000_000_000).optional(),
  validation_path: z.string().min(1).optional(),
  checkpoint_backup_dir: z.string().min(1).optional(),
  seed: z.number().int().min(0).max(2_147_483_647).optional(),
  learning_rate: z.number().positive().max(1).optional(),
  weight_decay: z.number().min(0).max(10).optional(),
  warmup_steps: z.number().int().min(0).max(10_000_000).optional(),
  min_lr_ratio: z.number().min(0).max(1).optional(),
  gradient_accumulation_steps: z.number().int().min(1).max(1024).optional(),
  gradient_clip: z.number().positive().max(1_000).optional(),
  bf16: z.boolean().optional(),
  checkpoint_interval_steps: z.number().int().min(1).max(10_000_000).optional(),
  checkpoint_interval_seconds: z.number().int().min(1).max(86_400).optional(),
  keep_checkpoints: z.number().int().min(1).max(100).optional(),
  log_interval_steps: z.number().int().min(1).max(1_000_000).optional(),
}).strict();

/** A Hugging Face dataset repo id such as `org/name`. */
export const huggingFaceRepoIdSchema = z.string().regex(
  /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/,
  "huggingface.repo must be a Hugging Face dataset id such as org/name",
);

/**
 * Optional Hugging Face source for `dataset_prebuilt`. When present, the split
 * paths are files inside that dataset repo rather than local paths. Like
 * `base_model` + `base_model_revision`, pin `revision` to an immutable commit
 * for reproducible runs; an unpinned source uses the cached `main` snapshot.
 */
export const datasetColumnsSchema = z.union([
  z.object({
    input: z.string().min(1),
    output: z.string().min(1),
  }).strict(),
  /** A chat column of `{role, content}` turns; its first user turn and reply become one example. */
  z.object({ messages: z.string().min(1) }).strict(),
]);

export const huggingFaceDatasetSourceSchema = z.object({
  repo: huggingFaceRepoIdSchema,
  revision: baseModelRevisionSchema.optional(),
  /**
   * Field names for plain JSONL or Parquet records such as `{"text": ..., "label": ...}`,
   * or `{messages}` for a chat column. Each record becomes a chat row with the
   * spec's compiled system message. Omit for files that are already TT chat JSONL.
   */
  columns: datasetColumnsSchema.optional(),
}).strict();

/** True for a contained path inside a repo, such as `data/train.jsonl`. */
export function isRepoRelativePath(value: string): boolean {
  if (/^(?:[A-Za-z]:|[/\\]|file:)/.test(value)) return false;
  return value.split(/[/\\]/).every((part) => part !== "" && part !== "." && part !== "..");
}

export const datasetPrebuiltSchema = z.object({
  training: z.string().min(1),
  validation: z.string().min(1).optional(),
  test: z.string().min(1).optional(),
  format: datasetFormatSchema.default("chat_jsonl"),
  huggingface: huggingFaceDatasetSourceSchema.optional(),
}).strict().superRefine((dataset, context) => {
  if (!dataset.validation && !dataset.test) {
    context.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["validation"],
      message: "Provide a distinct validation or test split for held-out evaluation",
    });
  }
  if (!dataset.huggingface) return;
  for (const key of ["training", "validation", "test"] as const) {
    const value = dataset[key];
    if (value === undefined) continue;
    if (!isRepoRelativePath(value)) {
      context.addIssue({
        code: z.ZodIssueCode.custom,
        path: [key],
        message: `With dataset_prebuilt.huggingface, ${key} must be a file path inside the dataset repo, such as data/${key}.jsonl`,
      });
    } else if (value.toLowerCase().endsWith(".parquet")) {
      if (!dataset.huggingface.columns) {
        context.addIssue({
          code: z.ZodIssueCode.custom,
          path: [key],
          message: `${key} is a Parquet file; set dataset_prebuilt.huggingface.columns to map its records`,
        });
      }
    } else if (!value.toLowerCase().endsWith(".jsonl")) {
      context.addIssue({
        code: z.ZodIssueCode.custom,
        path: [key],
        message: `${key} must be a .jsonl or .parquet file; CSV and other formats are not supported yet`,
      });
    }
  }
});

/**
 * Provenance of a dataset resolved from the Hugging Face cache. Recorded on the
 * run request and report so every run names the exact repo commit and file
 * digests it trained and evaluated on.
 */
const datasetSourceFileSchema = z.object({
  path: z.string().min(1),
  size_bytes: z.number().int().nonnegative(),
  sha256: z.string().regex(/^[a-f0-9]{64}$/),
}).strict();

const datasetConversionStatsSchema = z.object({
  records: z.number().int().nonnegative(),
  kept: z.number().int().nonnegative(),
  skipped_missing_fields: z.number().int().nonnegative(),
  dropped_duplicate_inputs: z.number().int().nonnegative(),
  dropped_eval_overlap: z.number().int().nonnegative(),
}).strict();

export const datasetSourceSchema = z.object({
  provider: z.literal("huggingface"),
  repo: huggingFaceRepoIdSchema,
  requested_revision: baseModelRevisionSchema.nullable(),
  revision: baseModelRevisionSchema,
  pinned: z.boolean(),
  columns: datasetColumnsSchema.nullable(),
  /** Per-split record accounting when `columns` converted plain JSONL records. */
  conversion: z.object({
    training: datasetConversionStatsSchema,
    validation: datasetConversionStatsSchema.optional(),
    test: datasetConversionStatsSchema.optional(),
  }).strict().nullable().optional(),
  snapshot_path: z.string().min(1),
  files: z.object({
    training: datasetSourceFileSchema,
    validation: datasetSourceFileSchema.optional(),
    test: datasetSourceFileSchema.optional(),
  }).strict(),
}).strict();

export const adapterDatasetRlSchema = z.object({
  algorithm: z.literal("reinforce").default("reinforce"),
  reward: z.enum(["numeric_accuracy", "exact_match"]),
  steps: z.number().int().min(1).max(10_000),
  learning_rate: z.number().positive().max(0.001).default(0.00001),
  max_new_tokens: z.number().int().min(1).max(256).default(32),
}).strict();

export const adapterEnvironmentRlSchema = z.object({
  environment: z.enum(["liars_dice", "hanabi"]),
  algorithm: z.literal("grpo").default("grpo"),
  steps: z.number().int().min(1).max(10_000).default(36),
  group_size: z.number().int().min(2).max(64).default(8),
  learning_rate: z.number().positive().max(0.001).default(0.00002),
  kl_beta: z.number().min(0).max(1).default(0.02),
  max_new_tokens: z.number().int().min(16).max(512).default(64),
  temperature: z.number().positive().max(2).default(0.8),
  self_play_ratio: z.number().min(0).max(1).default(0.5),
  eval_games: z.number().int().min(4).max(1000).default(50),
}).strict();

export const adapterRlSchema = z.union([adapterDatasetRlSchema, adapterEnvironmentRlSchema]);
export type AdapterDatasetRl = z.infer<typeof adapterDatasetRlSchema>;
export type AdapterEnvironmentRl = z.infer<typeof adapterEnvironmentRlSchema>;
export type AdapterRl = z.infer<typeof adapterRlSchema>;

export function isEnvironmentRl(rl: AdapterRl | undefined): rl is AdapterEnvironmentRl {
  return Boolean(rl && "environment" in rl);
}

export function adapterRlError(
  { rl, max_seq_length }: { rl?: AdapterRl; max_seq_length?: number },
  remote: boolean, rows: readonly { output: string }[],
): string | undefined {
  if (!rl) return;
  if (remote) return "Adapter RL supports local CUDA only.";
  if (rl.max_new_tokens >= (max_seq_length ?? 2048)) return "RL max_new_tokens must be below max_seq_length.";
  if (isEnvironmentRl(rl)) return;
  const valid = rl.reward === "numeric_accuracy"
    ? (value: string) => /^[+-]?[0-9]+(?:\.[0-9]+)?$/.test(value.trim())
    : (value: string) => !!value.trim();
  if (rows.some(row => !valid(row.output))) return "Adapter RL requires targets compatible with " + rl.reward + ".";
}

export const adapterAbliterationSchema = z.object({
  harmless_dataset: z.string().min(1),
  strength: z.number().positive().max(3).default(1.0),
  max_prompts: z.number().int().min(4).max(4096).default(128),
  batch_size: z.number().int().min(1).max(128).default(8),
  pool_reasoning: z.boolean().default(true),
  auto_layers: z.boolean().default(false),
  norm_preserving: z.boolean().default(true),
  kl_eval_prompts: z.number().int().min(0).max(512).default(64),
  min_layer: z.number().int().min(0).optional(),
  max_layer: z.number().int().min(0).optional(),
}).strict();
export type AdapterAbliteration = z.infer<typeof adapterAbliterationSchema>;

export function adapterAbliterationError(
  { abliteration, rl }: { abliteration?: AdapterAbliteration; rl?: AdapterRl },
  remote: boolean,
): string | undefined {
  if (!abliteration) return;
  if (remote) return "Adapter abliteration supports local CUDA only.";
  if (rl) return "Adapter abliteration cannot be combined with hyperparameters.rl in the same run.";
  if (abliteration.auto_layers && (abliteration.min_layer !== undefined || abliteration.max_layer !== undefined)) {
    return "abliteration.auto_layers cannot be combined with explicit min_layer or max_layer.";
  }
  if (
    abliteration.min_layer !== undefined
    && abliteration.max_layer !== undefined
    && abliteration.min_layer > abliteration.max_layer
  ) {
    return "abliteration.min_layer must be less than or equal to abliteration.max_layer.";
  }
}

export const fineTuneHyperparametersSchema = z.object({
  rl: adapterRlSchema.optional(),
  abliteration: adapterAbliterationSchema.optional(),
  n_epochs: z.number().int().min(1).max(20).default(1),
  seed: z.number().int().min(0).max(4294967295).optional(),
  learning_rate: z.number().positive().optional(),
  batch_size: z.number().int().min(1).optional(),
  lora_rank: z.number().int().min(1).optional(),
  lora_alpha: z.number().int().min(1).optional(),
  lora_dropout: z.number().min(0).max(1).optional(),
  max_seq_length: z.number().int().min(128).max(32768).optional(),
  gradient_accumulation_steps: z.number().int().min(1).optional(),
  max_eval_examples: z.number().int().min(1).optional(),
  /** Immutable Hugging Face commit used by every stage of the run. */
  base_model_revision: baseModelRevisionSchema.optional(),
}).strict();

/** Uncertified base models must pin the exact Hugging Face commit they train. */
function requirePinnedUncertifiedModel(
  spec: { base_model: string; hyperparameters?: { base_model_revision?: string } }
    | { spec_snapshot: { base_model: string }; hyperparameters?: { base_model_revision?: string } },
  context: z.RefinementCtx,
): void {
  const baseModel = "spec_snapshot" in spec ? spec.spec_snapshot.base_model : spec.base_model;
  if (isCertifiedTrainingModel(baseModel) || spec.hyperparameters?.base_model_revision) return;
  context.addIssue({
    code: z.ZodIssueCode.custom,
    path: ["hyperparameters", "base_model_revision"],
    message: uncertifiedRevisionError(baseModel).message,
  });
}

export const fineTuneRunRequestSchema = z.object({
  run_id: z.string().uuid(),
  user_id: z.string().min(1),
  behavior_spec_id: z.string().uuid(),
  run_number: z.number().int().min(1),
  spec_snapshot: specSnapshotSchema,
  hyperparameters: fineTuneHyperparametersSchema.default({ n_epochs: 1 }),
  dataset_prebuilt: datasetPrebuiltSchema.optional(),
  dataset_source: datasetSourceSchema.optional(),
}).strict().superRefine((request, context) => {
  requirePinnedUncertifiedModel(request, context);
  if (request.spec_snapshot.examples.length === 0 && !request.dataset_prebuilt) {
    context.addIssue({
      code: z.ZodIssueCode.custom,
      path: ["spec_snapshot", "examples"],
      message: "Add examples or provide dataset_prebuilt training and validation files",
    });
  }
});

export const evalExampleResultSchema = z.object({
  prompt: z.string(),
  expected: z.string(),
  actual: z.string(),
  passed: z.boolean(),
  score: z.number().min(0).max(1),
  reasoning: z.string().nullable(),
  latency_ms: z.number().int().nonnegative(),
  scored_by: z.enum(["exact_match", "json_fields", "non_refusal", "heuristic"]).optional(),
}).strict();

export const jsonFieldMetricsSchema = z.object({
  fields: z.array(z.string()),
  valid_json_count: z.number().int().nonnegative(),
  valid_json_rate: z.number().min(0).max(1),
  schema_match_count: z.number().int().nonnegative(),
  schema_match_rate: z.number().min(0).max(1),
  all_fields_match_count: z.number().int().nonnegative(),
  all_fields_match_rate: z.number().min(0).max(1),
  field_accuracy: z.record(z.string(), z.object({
    correct: z.number().int().nonnegative(),
    total: z.number().int().nonnegative(),
    accuracy: z.number().min(0).max(1),
  }).strict()),
}).strict();

export const evalSplitSchema = z.enum([
  "spec_examples",
  "spec_holdout",
  "prebuilt_test",
  "prebuilt_validation",
  "general_regression",
]);

export const evalReportSchema = z.object({
  kind: z.enum(["baseline", "candidate"]),
  model_id: z.string(),
  total: z.number().int().nonnegative(),
  eval_examples_total: z.number().int().nonnegative(),
  eval_examples_used: z.number().int().nonnegative(),
  eval_truncated: z.boolean(),
  eval_split: evalSplitSchema.optional(),
  eval_sample_seed: z.number().int().nullable().optional(),
  avg_score: z.number().min(0).max(1),
  pass_rate: z.number().min(0).max(1),
  exact_match_rate: z.number().min(0).max(1),
  avg_token_f1: z.number().min(0).max(1).optional(),
  avg_latency_ms: z.number().int().nonnegative(),
  cached: z.boolean().optional(),
  cache_key: z.string().optional(),
  results: z.array(evalExampleResultSchema),
  artifact_uri: z.string(),
  scoring_method: z.enum(["heuristic", "exact_match", "json_fields", "non_refusal"]),
  inference_provider: z.enum(["none", "transformers"]).optional(),
  scoring_mode: z.enum(["exact_match", "json_fields", "non_refusal"]).optional(),
  json_field_metrics: jsonFieldMetricsSchema.optional(),
  generation_config: z.record(z.string(), z.unknown()).optional(),
  log_uri: z.string().optional(),
}).strict();

export const comparisonReportSchema = z.object({
  avg_score_delta: z.number(),
  pass_rate_delta: z.number(),
  exact_match_rate_delta: z.number(),
  token_f1_delta: z.number().optional(),
  regressions: z.number().int().nonnegative(),
  improvements: z.number().int().nonnegative(),
  regressed_examples: z.array(z.object({
    prompt: z.string(),
    old_score: z.number(),
    new_score: z.number(),
  }).strict()),
}).strict();

const trainingPhaseSchema = z.object({
  provider: z.enum(["local-uv", "aws-ssh", "local"]),
  trainer: z.object({ id: z.string().min(1), sha256: z.string().regex(/^[a-f0-9]{64}$/) }).optional(),
  training_job_name: z.string(),
  model_artifact_uri: z.string().optional(),
  base_model_artifact_uri: z.string().optional(),
  metrics: z.record(z.string(), z.unknown()).nullable(),
  exit_code: z.number().int().nullable(),
  log_uri: z.string(),
  command: z.array(z.string()).optional(),
}).strict();

export const trainingReportSchema = trainingPhaseSchema.extend({
  supervised: trainingPhaseSchema.extend({ sha256: z.string().regex(/^[a-f0-9]{64}$/), model_artifact_uri: z.string() }).optional(),
});

/**
 * What produced a run, recorded once in the report so it travels with
 * the run when shared: software and host, execution target, exact inputs (spec,
 * base model, data) by digest, and the training configuration.
 */
export const runProvenanceSchema = z.object({
  schema_version: z.literal(1),
  recorded_at: z.string(),
  software: z.object({
    tt_version: z.string(),
    node_version: z.string(),
    platform: z.string(),
    arch: z.string(),
    runtime_fingerprint: z.string(),
    python_lock_sha256: z.string().nullable(),
  }).strict(),
  execution: z.object({
    target: z.enum(["local", "aws"]),
    training_backend: z.string(),
    instance_id: z.string().optional(),
    region: z.string().optional(),
  }).strict(),
  spec: z.object({
    behavior_spec_id: z.string(),
    run_number: z.number().int(),
    snapshot_sha256: z.string(),
    system_prompt_sha256: z.string(),
    file_path: z.string().optional(),
    file_sha256: z.string().optional(),
  }).strict(),
  base_model: z.object({
    id: z.string(),
    revision: z.string().nullable(),
    fingerprint: z.string().nullable(),
  }).strict(),
  data: z.object({
    prebuilt: z.boolean(),
    format: z.string().nullable(),
    file_sha256: z.record(z.string(), z.string()),
    compiled_training_sha256: z.string().nullable(),
    training_examples: z.number().int().nonnegative().nullable(),
    eval_split: z.string(),
    eval_sample_seed: z.number().int(),
    eval_examples_total: z.number().int().nonnegative(),
    eval_examples_used: z.number().int().nonnegative(),
  }).strict(),
  training: z.object({
    hyperparameters: z.record(z.string(), z.unknown()),
    exit_code: z.number().int().nullable(),
    log_uri: z.string(),
  }).strict(),
  /** Hash over request, runtime, preparation config and input digests. */
  source_fingerprint: z.string(),
}).strict();

export const benchmarkStrategySchema = z.enum(["static", "adaptive"]);
export type BenchmarkStrategy = z.infer<typeof benchmarkStrategySchema>;

export const benchmarkScoreMethodSchema = z.enum([
  "static",
  "tiny_anchor",
  "adaptive_irt",
  "adaptive_uncalibrated",
]);

export const benchmarkScoreSchema = z.object({
  correct: z.number().int().nonnegative(),
  total: z.number().int().nonnegative(),
  accuracy_pct: z.number(),
  raw_accuracy_pct: z.number().optional(),
  method: benchmarkScoreMethodSchema.optional(),
  theta: z.number().optional(),
  theta_se: z.number().nonnegative().optional(),
  pool_size: z.number().int().nonnegative().optional(),
  stopped_early: z.boolean().optional(),
}).strict();

export const benchmarkSuiteEntrySchema = z.object({
  base: benchmarkScoreSchema.optional(),
  adapter: benchmarkScoreSchema.optional(),
  delta_pct: z.number().optional(),
}).strict();

export const benchmarkReportSchema = z.object({
  model: z.string().min(1),
  revision: z.string().nullable().optional(),
  adapter: z.string().nullable().optional(),
  strategy: benchmarkStrategySchema.optional(),
  seed: z.number().int(),
  suites: z.record(z.string(), benchmarkSuiteEntrySchema),
  duration_seconds: z.number().nonnegative(),
  cuda_device: z.string().optional(),
}).strict();
export type BenchmarkReport = z.infer<typeof benchmarkReportSchema>;

export const runReportSchema = z.object({
  run_id: z.string().uuid(),
  behavior_spec_id: z.string().uuid(),
  user_id: z.string(),
  run_number: z.number().int().min(1),
  base_model: z.string(),
  fine_tuned_model_id: z.string(),
  status: z.enum(["completed", "failed"]),
  baseline: evalReportSchema,
  candidate: evalReportSchema,
  comparison: comparisonReportSchema,
  reinforcement: z.object({
    settings: adapterRlSchema,
    supervised: evalReportSchema,
    base_to_supervised: comparisonReportSchema,
    supervised_to_rl: comparisonReportSchema,
  }).strict().optional(),
  task_quality: taskQualityGateSchema.optional(),
  general_regression: z.object({
    dataset_uri: z.string(),
    dataset_sha256: z.string().regex(/^[a-f0-9]{64}$/),
    baseline: evalReportSchema,
    candidate: evalReportSchema,
    comparison: comparisonReportSchema,
    policy: z.object({
      max_score_drop: z.number().min(0).max(1),
      max_pass_rate_drop: z.number().min(0).max(1),
    }).strict(),
    passed: z.boolean(),
    failures: z.array(z.string()),
  }).strict().optional(),
  benchmarks: benchmarkReportSchema.optional(),
  training: trainingReportSchema,
  provenance: runProvenanceSchema.optional(),
  artifact_uris: z.object({
    dataset: z.string(),
    baseline_eval: z.string(),
    candidate_eval: z.string(),
    general_baseline_eval: z.string().optional(),
    general_candidate_eval: z.string().optional(),
    report: z.string(),
  }).strict(),
  run_metadata: z.object({
    base_model: z.string(),
    fine_tuned_model_id: z.string(),
    dataset_prebuilt: z.boolean(),
    dataset_format: datasetFormatSchema.nullable().optional(),
    dataset_uri: z.string(),
    dataset_source: datasetSourceSchema.optional(),
    spec_example_count: z.number().int().nonnegative(),
    training_example_count: z.number().int().nonnegative().nullable(),
    eval_examples_total: z.number().int().nonnegative(),
    eval_examples_used: z.number().int().nonnegative(),
    eval_split: evalSplitSchema.optional(),
    eval_sample_seed: z.number().int().nullable().optional(),
    started_at: z.string(),
    completed_at: z.string(),
    elapsed_ms: z.number().int().nonnegative(),
    elapsed_seconds: z.number().nonnegative(),
  }).strict(),
  created_at: z.string(),
}).strict();

const inferenceConfigSchema = z.object({
  batchSize: z.number().int().min(1).max(128).default(4),
  maxNewTokens: z.number().int().min(1).default(256),
  temperature: z.number().min(0).default(0),
  topP: z.number().min(0).max(1).default(1),
  device: z.enum(["cuda", "cpu"]).default("cuda"),
}).strict();

const scoringConfigSchema = z.object({
  mode: z.enum(["exact_match", "json_fields", "non_refusal"]).default("exact_match"),
  fields: z.array(z.string().min(1)).optional(),
}).strict();

export const evaluationConfigSchema = z.object({
  inference: inferenceConfigSchema.default({
    batchSize: 4,
    maxNewTokens: 256,
    temperature: 0,
    topP: 1,
    device: "cuda",
  }),
  scoring: scoringConfigSchema.default({ mode: "exact_match" }),
  timeoutMs: z.number().int().min(100).default(1_800_000),
  maxExamples: z.number().int().min(1).optional(),
  sampleSeed: z.number().int().optional(),
  baselineCache: z.boolean().default(true),
  taskQuality: taskQualityPolicySchema.optional(),
  generalRegression: z.object({
    dataset: z.string().min(1),
    systemPrompt: z.string().optional(),
    scoring: scoringConfigSchema.optional(),
    maxScoreDrop: z.number().min(0).max(1).default(0.03),
    maxPassRateDrop: z.number().min(0).max(1).default(0.05),
  }).strict().optional(),
  benchmarks: z.object({
    suites: z.array(z.string().min(1)).min(1),
    benchmarksDir: z.string().min(1).optional(),
    strategy: benchmarkStrategySchema.default("static"),
    minExamples: z.number().int().min(1).optional(),
    maxExamples: z.number().int().min(1).optional(),
    targetSe: z.number().positive().max(2).optional(),
    batchSize: z.number().int().min(1).max(64).default(16),
    seed: z.number().int().min(0).default(42),
  }).strict().optional(),
}).strict();

export const localRunnerConfigSchema = z.object({
  gpu: z.object({
    provider: z.literal("aws"),
    instanceId: z.string().regex(/^i-[a-f0-9]{8,17}$/),
    profile: z.string().min(1).optional(),
    region: z.string().min(1).optional(),
    user: z.string().regex(/^[a-z_][a-z0-9_-]*$/i),
    identityFile: z.string().min(1).optional(),
    privateIp: z.boolean().default(false),
    maxSeconds: z.number().int().min(60).max(604800).default(86400),
  }).strict().optional(),
  storeRoot: z.string().optional(),
  artifactRoot: z.string().default(DEFAULT_ARTIFACT_ROOT),
  dryRun: z.boolean().default(false),
  paths: z.object({
    baseModel: z.string().optional(),
    modelCache: z.string().optional(),
  }).strict().default({}),
  evaluation: evaluationConfigSchema.default({
    inference: {
      batchSize: 4,
      maxNewTokens: 256,
      temperature: 0,
      topP: 1,
      device: "cuda",
    },
    scoring: { mode: "exact_match" },
    timeoutMs: 1_800_000,
    baselineCache: true,
  }),
}).strict();

// User-authored project configuration. Runtime defaults are applied only by the resolver.
export const projectRuntimeSchema = z.object({
  gpu: localRunnerConfigSchema.shape.gpu,
  artifactRoot: z.string().min(1).optional(),
  storeRoot: z.string().min(1).optional(),
  paths: z.object({ baseModel: z.string().min(1).optional(), modelCache: z.string().min(1).optional() }).strict().optional(),
}).strict();
const projectWorkflowFields = {
  evaluation: evaluationConfigSchema.optional(),
  runtime: projectRuntimeSchema.optional(),
  pipeline: pipelineDocumentSchema.optional(),
};

export const localFoundationSpecFileSchema = behaviorSpecSchema.extend({
  ...projectWorkflowFields,
  engine: z.literal("foundation"),
  id: z.string().uuid().optional(),
  examples: z.array(behaviorSpecExampleSchema).min(2),
  foundation: foundationHyperparametersSchema,
});

export const localAdapterSpecFileSchema = specSnapshotSchema.extend({
  ...projectWorkflowFields,
  engine: z.literal("adapter").optional(),
  id: z.string().uuid().optional(),
  hyperparameters: fineTuneHyperparametersSchema.optional(),
  dataset_prebuilt: datasetPrebuiltSchema.optional(),
}).strict().superRefine(requirePinnedUncertifiedModel);

/**
 * One typed question a decision model answers per input. Example outputs are
 * the answer labels: a choice key, `true`/`false`, or a score level index.
 */
export const decisionQuestionSchema = z.discriminatedUnion("type", [
  z.object({
    type: z.literal("choice"),
    /** Answer label -> description the model reads. Key order is option order. */
    criteria: z.record(z.string().min(1), z.string()).refine(
      (criteria) => Object.keys(criteria).length >= 2 && Object.keys(criteria).length <= 32,
      "A choice decision needs 2 to 32 labels.",
    ),
  }).strict(),
  z.object({
    type: z.literal("noul"),
    criteria: z.object({ true: z.string().optional(), false: z.string().optional() }).strict().optional(),
  }).strict(),
  z.object({
    type: z.literal("score"),
    /** Level descriptions, index 0 first; example outputs are level indices. */
    criteria: z.array(z.string().min(1)).min(2).max(10),
  }).strict(),
]);

export const decisionHyperparametersSchema = z.object({
  n_epochs: z.number().int().min(1).max(50).optional(),
  learning_rate: z.number().positive().max(1).optional(),
  batch_size: z.number().int().min(1).max(256).optional(),
  eval_batch_size: z.number().int().min(1).max(256).optional(),
  /** Train only the decision head; faster on CPU, usually less accurate. */
  freeze_encoder: z.boolean().optional(),
  /** Shuffle option order per training row so the head learns meaning, not position. */
  shuffle_options: z.boolean().optional(),
  seed: z.number().int().min(0).max(2_147_483_647).optional(),
  device: z.enum(["auto", "cpu", "cuda", "mps"]).optional(),
}).strict();

export const localDecisionSpecFileSchema = behaviorSpecSchema.extend({
  ...projectWorkflowFields,
  engine: z.literal("decision"),
  examples: z.array(behaviorSpecExampleSchema.extend({
    group: z.string().trim().min(1).optional(),
  })).default([]),
  id: z.string().uuid().optional(),
  // Refine first: a union member must report an issue, not throw, for other engines' specs.
  base_model: z.string()
    .refine(isDecisionModel, `Unsupported decision model. Supported decision models: ${DECISION_MODELS.map((model) => model.id).join(", ")}`)
    .transform((value) => canonicalizeDecisionModel(value)),
  decision: decisionQuestionSchema,
  hyperparameters: decisionHyperparametersSchema.optional(),
});

/** Answer labels in option order; example outputs must be one of these. */
export function decisionLabels(question: z.infer<typeof decisionQuestionSchema>): string[] {
  if (question.type === "choice") return Object.keys(question.criteria);
  if (question.type === "noul") return ["false", "true"];
  return question.criteria.map((_, index) => String(index));
}

export const localBehaviorSpecFileSchema = z.union([
  localFoundationSpecFileSchema,
  localDecisionSpecFileSchema,
  localAdapterSpecFileSchema,
]).superRefine((spec, ctx) => {
  if (spec.engine === "decision" && spec.evaluation?.taskQuality) {
    ctx.addIssue({ code: "custom", path: ["evaluation", "taskQuality"], message: "Task quality acceptance currently supports adapter models only." });
  }
  if (spec.pipeline && isFoundationPipeline(parsePipeline(spec.pipeline)) !== (spec.engine === "foundation")) {
    ctx.addIssue({ code: "custom", path: ["pipeline"], message: "Pipeline engine must match the spec engine." });
  }
  if (spec.engine === "foundation" && (spec.evaluation || spec.runtime?.storeRoot || spec.runtime?.paths)) {
    ctx.addIssue({ code: "custom", path: ["runtime"], message: "Foundation uses foundation settings for evaluation and checkpoints; runtime.artifactRoot and runtime.gpu are supported." });
  }
  if (spec.engine === "decision" && (spec.evaluation || spec.runtime?.gpu || spec.runtime?.storeRoot || spec.runtime?.paths)) {
    ctx.addIssue({ code: "custom", path: ["runtime"], message: "Decision specs support runtime.artifactRoot only; the device is set in hyperparameters.device." });
  }
});

export type BehaviorSpecExample = z.infer<typeof behaviorSpecExampleSchema>;
export type BehaviorSpec = z.infer<typeof behaviorSpecSchema>;
export type SpecSnapshot = z.infer<typeof specSnapshotSchema>;
export type FineTuneHyperparameters = z.infer<typeof fineTuneHyperparametersSchema>;
export type FineTuneRunRequest = z.infer<typeof fineTuneRunRequestSchema>;
export type HuggingFaceDatasetSource = z.infer<typeof huggingFaceDatasetSourceSchema>;
export type DatasetSource = z.infer<typeof datasetSourceSchema>;
export type FoundationHyperparameters = z.infer<typeof foundationHyperparametersSchema>;
export type LocalAdapterSpecFile = z.infer<typeof localAdapterSpecFileSchema>;
export type LocalFoundationSpecFile = z.infer<typeof localFoundationSpecFileSchema>;
export type LocalDecisionSpecFile = z.infer<typeof localDecisionSpecFileSchema>;
export type DecisionQuestion = z.infer<typeof decisionQuestionSchema>;
export type DecisionHyperparameters = z.infer<typeof decisionHyperparametersSchema>;
export type LocalBehaviorSpecFile = z.infer<typeof localBehaviorSpecFileSchema>;

export function isFoundationSpecFile(
  spec: LocalBehaviorSpecFile,
): spec is LocalFoundationSpecFile {
  return spec.engine === "foundation";
}

export function isDecisionSpecFile(
  spec: LocalBehaviorSpecFile,
): spec is LocalDecisionSpecFile {
  return spec.engine === "decision";
}
export type EvalExampleResult = z.infer<typeof evalExampleResultSchema>;
export type EvalSplit = z.infer<typeof evalSplitSchema>;
export type EvalReport = z.infer<typeof evalReportSchema>;
export type ComparisonReport = z.infer<typeof comparisonReportSchema>;
export type TrainingReport = z.infer<typeof trainingReportSchema>;
export type RunReport = z.infer<typeof runReportSchema>;
export type RunProvenance = z.infer<typeof runProvenanceSchema>;
export type LocalRunnerConfig = z.infer<typeof localRunnerConfigSchema>;
