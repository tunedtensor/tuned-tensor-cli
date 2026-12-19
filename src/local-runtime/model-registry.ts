import { lstat, readdir } from "node:fs/promises";
import { isAbsolute, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { verifyTarGzipArchive } from "./artifacts.js";
import {
  MODEL_PROFILE_REGISTRY,
  type CertifiedModelProfile,
  type ModelLoader,
} from "./model-profiles.js";

export type { ModelLoader } from "./model-profiles.js";

function certifiedRevision(modelId: string): string {
  const entry = MODEL_PROFILE_REGISTRY.certified_models.find((item) => item.id === modelId);
  if (!entry) throw new Error(`Missing certified model profile for ${modelId}`);
  return entry.revision;
}

/**
 * Immutable Hugging Face revision reviewed and certified for Qwen/Qwen3.5-2B.
 * Prefetch, training, evaluation, and serving reject any different revision.
 */
export const QWEN_3_5_2B_REVISION = certifiedRevision("Qwen/Qwen3.5-2B");

/**
 * Immutable Hugging Face revision reviewed and certified for Nemotron
 * 3.5 Lightning 30B-A3B-BF16 local fine-tuning. Prefetch, training,
 * evaluation, and serving reject any different revision.
 */
export const NEMOTRON_BF16_REVISION = certifiedRevision(
  "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
);

/** Immutable Hugging Face revision reviewed and certified for Muse Glimmer. */
export const MUSE_GLIMMER_BF16_REVISION = certifiedRevision("meta-models/Muse-Glimmer-30B");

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

function toTrainingModel(entry: CertifiedModelProfile): TrainingModel {
  return {
    id: entry.id,
    family: entry.family,
    defaultRevision: entry.revision,
    modelLoader: entry.training.model_loader,
    defaultLearningRate: entry.training.learning_rate,
    defaultPerDeviceBatchSize: entry.training.per_device_batch_size,
    defaultGradientAccumulationSteps: entry.training.gradient_accumulation_steps,
    defaultLoraRank: entry.training.lora_rank,
    defaultLoraAlpha: entry.training.lora_alpha,
    defaultLoraDropout: entry.training.lora_dropout,
    defaultMaxSeqLength: entry.training.max_seq_length,
    loraTargetModules: Array.isArray(entry.training.lora_target_modules)
      ? [...entry.training.lora_target_modules]
      : entry.training.lora_target_modules,
    gradientCheckpointing: entry.training.gradient_checkpointing,
  };
}

export const TRAINING_MODELS: TrainingModel[] = MODEL_PROFILE_REGISTRY.certified_models.map(
  toTrainingModel,
);

/** A Hugging Face model repository id such as `owner/name`. */
const HUGGING_FACE_REPO_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;

/**
 * Conservative defaults for an uncertified Hugging Face model. TT has not
 * reviewed its architecture, weights or memory needs, so the run must pin an
 * immutable `hyperparameters.base_model_revision` and loads without remote
 * code. The `auto` loader inspects `config.json` to select a matching family
 * profile or transformers AutoModel class. Users can still override defaults
 * in the spec.
 */
function uncertifiedTrainingModel(id: string): TrainingModel {
  const defaults = MODEL_PROFILE_REGISTRY.uncertified_defaults;
  return {
    id,
    family: defaults.family,
    modelLoader: defaults.model_loader,
    defaultLearningRate: defaults.learning_rate,
    defaultPerDeviceBatchSize: defaults.per_device_batch_size,
    defaultGradientAccumulationSteps: defaults.gradient_accumulation_steps,
    defaultLoraRank: defaults.lora_rank,
    defaultLoraAlpha: defaults.lora_alpha,
    defaultLoraDropout: defaults.lora_dropout,
    defaultMaxSeqLength: defaults.max_seq_length,
    loraTargetModules: Array.isArray(defaults.lora_target_modules)
      ? [...defaults.lora_target_modules]
      : defaults.lora_target_modules,
    gradientCheckpointing: defaults.gradient_checkpointing,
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

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function hasAnyArchitecture(
  config: Record<string, unknown>,
  expectedArchitectures: readonly string[],
): boolean {
  const architectures = config.architectures;
  return Array.isArray(architectures)
    && expectedArchitectures.some((candidate) => architectures.includes(candidate));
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
  const expectedFamily = expectedModelId
    ? resolveTrainingModel(expectedModelId).family
    : undefined;

  const matched = MODEL_PROFILE_REGISTRY.certified_models.find(
    (entry) => entry.config_contract.repo_model_type === config.model_type,
  );
  if (!matched) {
    throw new Error(`${label} is not a certified TT base-model architecture.`);
  }
  if (expectedFamily && expectedFamily !== matched.family) {
    throw new Error(`${label} does not match requested base model ${expectedModelId}.`);
  }

  const contract = matched.config_contract;
  if (!hasAnyArchitecture(config, contract.architectures)) {
    throw new Error(`${label} is not the certified ${matched.id} architecture.`);
  }

  let target: Record<string, unknown> = config;
  let fieldPrefix = "";
  if (contract.text_config_field) {
    const nested = config[contract.text_config_field];
    if (!isRecord(nested)) {
      throw new Error(`${label} is not the certified ${matched.id} architecture.`);
    }
    target = nested;
    fieldPrefix = `${contract.text_config_field}.`;
  }

  for (const [key, expected] of Object.entries(contract.expected_fields)) {
    if (target[key] !== expected) {
      throw new Error(
        `${label} is not the certified ${matched.id} architecture: `
        + `${fieldPrefix}${key} must be ${JSON.stringify(expected)}.`,
      );
    }
  }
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
