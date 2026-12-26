import { lstat, readdir } from "node:fs/promises";
import { isAbsolute, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { verifyTarGzipArchive } from "./artifacts.js";

/**
 * Immutable Hugging Face revision reviewed and certified for Qwen/Qwen3.5-2B.
 * Prefetch, training, evaluation, and serving reject any different revision.
 */
export const QWEN_3_5_2B_REVISION =
  "15852e8c16360a2fea060d615a32b45270f8a8fc";

/** Immutable Hugging Face revision reviewed and certified for Qwen/Qwen3.5-4B. */
export const QWEN_3_5_4B_REVISION =
  "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a";

/** Immutable Hugging Face revision reviewed and certified for Qwen/Qwen3.5-9B. */
export const QWEN_3_5_9B_REVISION =
  "c202236235762e1c871ad0ccb60c8ee5ba337b9a";

/** Immutable Hugging Face revision reviewed and certified for Qwen/Qwen3.8-27B. */
export const QWEN_3_8_27B_REVISION =
  "37561816e66b5b9153b1b64c10968c18c1e6f4a0";

/** Immutable Hugging Face revision reviewed and certified for google/gemma-4-E4B-it. */
export const GEMMA_4_E4B_REVISION =
  "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c";

/** Immutable Hugging Face revision reviewed and certified for google/gemma-4-12B-it. */
export const GEMMA_4_12B_REVISION =
  "43c9d014b231474fa7212dbb48a762566c2b255d";

/** Immutable Hugging Face revision reviewed and certified for google/gemma-4-26B-A4B-it. */
export const GEMMA_4_26B_A4B_REVISION =
  "4d7ae4984b7db7de8f8457170b3f1a419ee76d52";

/** Immutable Hugging Face revision reviewed and certified for openai/gpt-oss-20b. */
export const GPT_OSS_20B_REVISION =
  "6cee5e81ee83917806bbde320786a8fb61efebee";

/**
 * Immutable Hugging Face revision reviewed and certified for Nemotron
 * 3.5 Lightning 30B-A3B-BF16 local fine-tuning. Prefetch, training,
 * evaluation, and serving reject any different revision.
 */
export const NEMOTRON_BF16_REVISION =
  "ce38b6ab8b252b4b8ee7165b4605e93191cafd73";

/** Immutable Hugging Face revision reviewed and certified for Muse Glimmer. */
export const MUSE_GLIMMER_BF16_REVISION =
  "a4e59da52a7bc87ae7251dd5545c0dd437c44b68";

/**
 * How the bundled text-only runtime loads a training model. Causal-LM
 * checkpoints load through AutoModelForCausalLM; multimodal checkpoints whose
 * text tower is not registered in the causal-LM auto mapping load through
 * AutoModelForImageTextToText instead.
 */
export type ModelLoader = "causal_lm" | "image_text_to_text";

export interface TrainingModel {
  id: string;
  family: string;
  /** Immutable Hugging Face revision this training path is bound to, if any. */
  defaultRevision?: string;
  modelLoader: ModelLoader;
  defaultLearningRate: number;
  defaultPerDeviceBatchSize: number;
  defaultGradientAccumulationSteps: number;
  defaultLoraRank: number;
  defaultLoraAlpha: number;
  defaultLoraDropout: number;
  defaultMaxSeqLength: number;
  loraTargetModules: "all-linear" | string[];
  gradientCheckpointing: boolean;
}

export const TRAINING_MODELS: TrainingModel[] = [
  {
    id: "Qwen/Qwen3.5-2B",
    family: "qwen3_5",
    defaultRevision: QWEN_3_5_2B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: false,
  },
  {
    id: "Qwen/Qwen3.5-4B",
    family: "qwen3_5",
    defaultRevision: QWEN_3_5_4B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: false,
  },
  {
    id: "Qwen/Qwen3.5-9B",
    family: "qwen3_5",
    defaultRevision: QWEN_3_5_9B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "Qwen/Qwen3.8-27B",
    family: "qwen3_5",
    defaultRevision: QWEN_3_8_27B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "google/gemma-4-E4B-it",
    family: "gemma4",
    defaultRevision: GEMMA_4_E4B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "google/gemma-4-12B-it",
    family: "gemma4_unified",
    defaultRevision: GEMMA_4_12B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "google/gemma-4-26B-A4B-it",
    family: "gemma4",
    defaultRevision: GEMMA_4_26B_A4B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "openai/gpt-oss-20b",
    family: "gpt_oss",
    defaultRevision: GPT_OSS_20B_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
  {
    id: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    family: "nemotron_h",
    defaultRevision: NEMOTRON_BF16_REVISION,
    modelLoader: "causal_lm",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 1024,
    // Avoid one LoRA pair for every routed expert matrix. Adapt the shared
    // attention (q/k/v/o) and Mamba input projections instead, keeping the
    // adapter bounded. out_proj/conv1d are rejected by PEFT for Mamba models.
    loraTargetModules: ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj"],
    gradientCheckpointing: true,
  },
  {
    id: "meta-models/Muse-Glimmer-30B",
    family: "muse_glimmer",
    defaultRevision: MUSE_GLIMMER_BF16_REVISION,
    // Muse Glimmer is a vision-language model whose text tower is not exposed
    // through the causal-LM auto mapping, so the bundled runtime loads the full
    // conditional-generation checkpoint (vision tower frozen and unused) via
    // AutoModelForImageTextToText for text-only SFT.
    modelLoader: "image_text_to_text",
    defaultLearningRate: 0.00001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  },
];

/** A Hugging Face model repository id such as `owner/name`. */
const HUGGING_FACE_REPO_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

/**
 * Conservative defaults for an uncertified Hugging Face causal LM. TT has not
 * reviewed its architecture, weights or memory needs, so the run must pin an
 * immutable `hyperparameters.base_model_revision` and loads without remote
 * code. Users can still override the numeric defaults in the spec.
 */
function uncertifiedTrainingModel(id: string): TrainingModel {
  return {
    id,
    family: "uncertified",
    modelLoader: "causal_lm",
    defaultLearningRate: 0.0001,
    defaultPerDeviceBatchSize: 1,
    defaultGradientAccumulationSteps: 8,
    defaultLoraRank: 16,
    defaultLoraAlpha: 32,
    defaultLoraDropout: 0.05,
    defaultMaxSeqLength: 2048,
    loraTargetModules: "all-linear",
    gradientCheckpointing: true,
  };
}

function findCertifiedTrainingModel(modelId: string): TrainingModel | undefined {
  const normalized = modelId.trim().toLowerCase();
  return TRAINING_MODELS.find((candidate) => candidate.id.toLowerCase() === normalized);
}

/** Whether TT has reviewed and pinned this model's training path. */
export function isCertifiedTrainingModel(modelId: string): boolean {
  return findCertifiedTrainingModel(modelId) !== undefined;
}

/**
 * Resolve a certified model, or any other Hugging Face repo id as an
 * uncertified causal LM. Uncertified models require a pinned revision; see
 * `uncertifiedRevisionError`.
 */
export function resolveTrainingModel(modelId: string): TrainingModel {
  const model = findCertifiedTrainingModel(modelId);
  if (model) return model;
  const id = modelId.trim();
  if (HUGGING_FACE_REPO_ID.test(id)) return uncertifiedTrainingModel(id);
  throw new Error(
    `Unsupported base model "${modelId}". Use a certified model (${TRAINING_MODELS.map((item) => item.id).join(", ")}) `
    + "or a Hugging Face repo id such as owner/name.",
  );
}

/** Explain how to opt in to an uncertified model that has no pinned revision. */
export function uncertifiedRevisionError(modelId: string): Error {
  return new Error(
    `${modelId} is not a TT-certified base model. To fine-tune it anyway, set `
    + "hyperparameters.base_model_revision to its 40-character commit SHA "
    + `(see https://huggingface.co/${modelId}/commits/main). `
    + "Uncertified models load as text causal LMs with safetensors weights and no remote code.",
  );
}

export function canonicalizeTrainingModel(modelId: string): string {
  return resolveTrainingModel(modelId).id;
}

/** Resolve and enforce the immutable revision contract for a training model. */
export function resolveRequestedBaseModelRevision(
  modelId: string,
  requestedRevision?: string,
): string | undefined {
  const model = resolveTrainingModel(modelId);
  if (!isCertifiedTrainingModel(model.id) && !requestedRevision) {
    throw uncertifiedRevisionError(model.id);
  }
  if (
    model.defaultRevision
    && requestedRevision
    && requestedRevision !== model.defaultRevision
  ) {
    throw new Error(
      `${model.id} must use certified revision ${model.defaultRevision}; got ${requestedRevision}.`,
    );
  }
  return requestedRevision ?? model.defaultRevision;
}

/** Resolve the immutable revision a training model is bound to, if any. */
export function defaultBaseModelRevision(modelId: string): string | undefined {
  return resolveTrainingModel(modelId).defaultRevision;
}

/** Resolve how the bundled text-only runtime must load a training model. */
export function resolveModelLoader(modelId: string): ModelLoader {
  return resolveTrainingModel(modelId).modelLoader;
}

interface CertifiedArchitectureSpec {
  modelId: string;
  modelType: string;
  architecture: string;
  nestedTextConfig: boolean;
  fields: Readonly<Record<string, unknown>>;
}

const CERTIFIED_ARCHITECTURES: readonly CertifiedArchitectureSpec[] = [
  {
    modelId: "Qwen/Qwen3.5-2B",
    modelType: "qwen3_5",
    architecture: "Qwen3_5ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "qwen3_5_text",
      hidden_size: 2048,
      num_hidden_layers: 24,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      intermediate_size: 6144,
      vocab_size: 248320,
    },
  },
  {
    modelId: "Qwen/Qwen3.5-4B",
    modelType: "qwen3_5",
    architecture: "Qwen3_5ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "qwen3_5_text",
      hidden_size: 2560,
      num_hidden_layers: 32,
      num_attention_heads: 16,
      num_key_value_heads: 4,
      intermediate_size: 9216,
      vocab_size: 248320,
    },
  },
  {
    modelId: "Qwen/Qwen3.5-9B",
    modelType: "qwen3_5",
    architecture: "Qwen3_5ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "qwen3_5_text",
      hidden_size: 4096,
      num_hidden_layers: 32,
      num_attention_heads: 16,
      num_key_value_heads: 4,
      intermediate_size: 12288,
      vocab_size: 248320,
    },
  },
  {
    modelId: "Qwen/Qwen3.8-27B",
    modelType: "qwen3_5",
    architecture: "Qwen3_5ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "qwen3_5_text",
      hidden_size: 5120,
      num_hidden_layers: 64,
      num_attention_heads: 24,
      num_key_value_heads: 4,
      intermediate_size: 17408,
      vocab_size: 248320,
    },
  },
  {
    modelId: "google/gemma-4-E4B-it",
    modelType: "gemma4",
    architecture: "Gemma4ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "gemma4_text",
      hidden_size: 2560,
      num_hidden_layers: 42,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      intermediate_size: 10240,
      vocab_size: 262144,
      enable_moe_block: false,
      hidden_size_per_layer_input: 256,
    },
  },
  {
    modelId: "google/gemma-4-12B-it",
    modelType: "gemma4_unified",
    architecture: "Gemma4UnifiedForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "gemma4_unified_text",
      hidden_size: 3840,
      num_hidden_layers: 48,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      intermediate_size: 15360,
      vocab_size: 262144,
      enable_moe_block: false,
      hidden_size_per_layer_input: 0,
    },
  },
  {
    modelId: "google/gemma-4-26B-A4B-it",
    modelType: "gemma4",
    architecture: "Gemma4ForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "gemma4_text",
      hidden_size: 2816,
      num_hidden_layers: 30,
      num_attention_heads: 16,
      num_key_value_heads: 8,
      intermediate_size: 2112,
      vocab_size: 262144,
      num_experts: 128,
      top_k_experts: 8,
      enable_moe_block: true,
      hidden_size_per_layer_input: 0,
    },
  },
  {
    modelId: "openai/gpt-oss-20b",
    modelType: "gpt_oss",
    architecture: "GptOssForCausalLM",
    nestedTextConfig: false,
    fields: {
      hidden_size: 2880,
      num_hidden_layers: 24,
      num_attention_heads: 64,
      num_key_value_heads: 8,
      intermediate_size: 2880,
      vocab_size: 201088,
      num_local_experts: 32,
      num_experts_per_tok: 4,
    },
  },
  {
    modelId: "meta-models/Muse-Glimmer-30B",
    modelType: "muse_glimmer",
    architecture: "MuseGlimmerForConditionalGeneration",
    nestedTextConfig: true,
    fields: {
      model_type: "muse_glimmer_text",
      hidden_size: 6656,
      num_hidden_layers: 52,
      num_attention_heads: 32,
      num_key_value_heads: 2,
      intermediate_size: 19968,
      vocab_size: 202048,
    },
  },
  {
    modelId: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    modelType: "nemotron_h",
    architecture: "NemotronHForCausalLM",
    nestedTextConfig: false,
    fields: {
      hidden_size: 2688,
      num_hidden_layers: 52,
      num_attention_heads: 32,
      num_key_value_heads: 2,
      intermediate_size: 1856,
      vocab_size: 131072,
      n_routed_experts: 128,
      num_experts_per_tok: 6,
      num_nextn_predict_layers: 1,
      max_position_embeddings: 262144,
    },
  },
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function hasArchitecture(config: Record<string, unknown>, architecture: string): boolean {
  const architectures = config.architectures;
  return Array.isArray(architectures) && architectures.includes(architecture);
}

function mismatchForSpec(
  config: Record<string, unknown>,
  label: string,
  spec: CertifiedArchitectureSpec,
): string | undefined {
  if (!hasArchitecture(config, spec.architecture)) {
    return `${label} is not the certified ${spec.modelId} architecture.`;
  }
  const target = spec.nestedTextConfig ? config.text_config : config;
  if (!isRecord(target)) {
    return `${label} is not the certified ${spec.modelId} architecture.`;
  }
  const prefix = spec.nestedTextConfig ? "text_config." : "";
  for (const [key, expected] of Object.entries(spec.fields)) {
    if (target[key] !== expected) {
      return (
        `${label} is not the certified ${spec.modelId} architecture: `
        + `${prefix}${key} must be ${JSON.stringify(expected)}.`
      );
    }
  }
  return undefined;
}

/** Reject a same-family snapshot that is not the certified architecture. */
export function assertCertifiedBaseModelConfig(
  value: unknown,
  label = "base-model config.json",
  expectedModelId?: string,
): void {
  if (!isRecord(value)) {
    throw new Error(`${label} must contain a JSON object.`);
  }
  const config = value;
  // Uncertified models have no reviewed architecture to compare against.
  if (expectedModelId && !isCertifiedTrainingModel(expectedModelId)) return;

  if (expectedModelId) {
    const canonical = canonicalizeTrainingModel(expectedModelId);
    const spec = CERTIFIED_ARCHITECTURES.find((item) => item.modelId === canonical);
    if (!spec) {
      throw new Error(`${label} is not a certified TT base-model architecture.`);
    }
    if (config.model_type !== spec.modelType) {
      throw new Error(`${label} does not match requested base model ${expectedModelId}.`);
    }
    const mismatch = mismatchForSpec(config, label, spec);
    if (mismatch) {
      // Check if it matches a different certified model in the same family.
      const other = CERTIFIED_ARCHITECTURES.find(
        (item) =>
          item.modelId !== spec.modelId
          && item.modelType === config.model_type
          && !mismatchForSpec(config, label, item),
      );
      if (other) {
        throw new Error(`${label} does not match requested base model ${expectedModelId}.`);
      }
      throw new Error(mismatch);
    }
    return;
  }

  const candidates = CERTIFIED_ARCHITECTURES.filter((item) => item.modelType === config.model_type);
  if (candidates.length === 0) {
    throw new Error(`${label} is not a certified TT base-model architecture.`);
  }
  for (const spec of candidates) {
    if (!mismatchForSpec(config, label, spec)) return;
  }
  if (candidates.length === 1) {
    throw new Error(mismatchForSpec(config, label, candidates[0]!)!);
  }
  throw new Error(
    `${label} is not a certified ${candidates.map((item) => item.modelId).join(" / ")} architecture.`,
  );
}

export interface ModelArtifactInspection {
  uri: string;
  path: string;
  kind: "file" | "directory";
  adapter_weight_file_count: number;
  adapter_weight_bytes: number;
  has_adapter_config: boolean;
}

export function localModelArtifactPath(uri: string): string {
  if (uri.startsWith("file://")) {
    const legacy = uri.slice("file://".length);
    if (process.platform === "win32" && /^[a-z]:[\\/]/i.test(legacy)) return resolve(legacy);
    return fileURLToPath(new URL(uri));
  }
  if (isAbsolute(uri)) return resolve(uri);
  if (/^[a-z][a-z0-9+.-]*:/i.test(uri)) {
    throw new Error(`Model artifact must be a local path or file URI: ${uri}`);
  }
  return resolve(uri);
}

function adapterWeightName(name: string): boolean {
  const lower = name.toLowerCase();
  return lower === "adapter_model.safetensors" || lower === "adapter_model.bin";
}

async function inspectAdapterDirectory(path: string): Promise<{
  count: number;
  bytes: number;
  hasConfig: boolean;
}> {
  let count = 0;
  let bytes = 0;
  let hasConfig = false;
  for (const entry of await readdir(path, { withFileTypes: true })) {
    const child = resolve(path, entry.name);
    if (entry.isSymbolicLink()) {
      throw new Error(`Model artifact must not contain symbolic links: ${child}`);
    }
    if (entry.isDirectory()) {
      const nested = await inspectAdapterDirectory(child);
      count += nested.count;
      bytes += nested.bytes;
      hasConfig ||= nested.hasConfig;
      continue;
    }
    if (!entry.isFile()) continue;
    const metadata = await lstat(child);
    if (adapterWeightName(entry.name) && metadata.size > 0) {
      count += 1;
      bytes += metadata.size;
    }
    if (entry.name.toLowerCase() === "adapter_config.json" && metadata.size > 0) {
      hasConfig = true;
    }
  }
  return { count, bytes, hasConfig };
}

export async function inspectModelArtifact(uri: string): Promise<ModelArtifactInspection> {
  const path = localModelArtifactPath(uri);
  const metadata = await lstat(path).catch(() => null);
  if (!metadata) throw new Error(`Model artifact does not exist: ${path}`);
  if (metadata.isSymbolicLink()) {
    throw new Error(`Model artifact must not be a symbolic link: ${path}`);
  }
  if (metadata.isDirectory()) {
    const adapter = await inspectAdapterDirectory(path);
    return {
      uri,
      path,
      kind: "directory",
      adapter_weight_file_count: adapter.count,
      adapter_weight_bytes: adapter.bytes,
      has_adapter_config: adapter.hasConfig,
    };
  }
  if (!metadata.isFile() || !path.toLowerCase().endsWith(".tar.gz")) {
    throw new Error(
      `Model artifact must be a PEFT adapter directory or .tar.gz archive: ${path}`,
    );
  }
  const archive = await verifyTarGzipArchive(path);
  return {
    uri,
    path,
    kind: "file",
    adapter_weight_file_count: archive.adapter_weight_entries,
    adapter_weight_bytes: archive.adapter_weight_bytes,
    has_adapter_config: archive.adapter_config_entries > 0,
  };
}

export async function assertUsableModelArtifact(
  uri: string,
): Promise<ModelArtifactInspection> {
  const inspection = await inspectModelArtifact(uri);
  if (
    inspection.adapter_weight_file_count === 0
    || inspection.adapter_weight_bytes === 0
  ) {
    throw new Error(
      `PEFT model artifact ${inspection.path} contains no non-empty adapter_model weights.`,
    );
  }
  if (!inspection.has_adapter_config) {
    throw new Error(
      `PEFT model artifact ${inspection.path} contains adapter weights but no non-empty adapter_config.json.`,
    );
  }
  return inspection;
}
