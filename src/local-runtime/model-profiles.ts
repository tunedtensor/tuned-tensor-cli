import { readFileSync } from "node:fs";
import { join } from "node:path";
import { z } from "zod";
import { localRuntimePackageRoot } from "./package-root.js";

/**
 * How the bundled text-only runtime loads a training/evaluation model:
 * - `causal_lm`: AutoModelForCausalLM
 * - `image_text_to_text`: AutoModelForImageTextToText (vision tower frozen)
 * - `multimodal_lm`: AutoModelForMultimodalLM (e.g. Inkling-2)
 * - `auto`: inspect config.json `model_type` & `architectures` to choose the
 *   registered family loader or matching transformers AutoModel class.
 */
export const modelLoaderSchema = z.enum([
  "causal_lm",
  "image_text_to_text",
  "multimodal_lm",
  "auto",
]);
export type ModelLoader = z.infer<typeof modelLoaderSchema>;

export const loraTargetModulesSchema = z.union([
  z.literal("all-linear"),
  z.array(z.string().min(1)).min(1),
]);
export type LoraTargetModules = z.infer<typeof loraTargetModulesSchema>;

const servingProfileSchema = z.object({
  tool_call_parser: z.string().min(1).optional(),
  disable_thinking_on_serve: z.boolean().default(false),
}).strict();

const architectureTraitsSchema = z.object({
  looped_layers: z.boolean().optional(),
  fused_moe_experts: z.boolean().optional(),
  residual_writer_leaves: z.array(z.string().min(1)).optional(),
}).strict();

export const modelFamilyProfileSchema = z.object({
  model_types: z.array(z.string().min(1)).min(1),
  model_loader: modelLoaderSchema,
  chat_template_kwargs: z.record(z.string(), z.unknown()).default({}),
  lora_target_modules: loraTargetModulesSchema.default("all-linear"),
  gradient_checkpointing: z.boolean().default(true),
  max_seq_length: z.number().int().positive().default(2048),
  serving: servingProfileSchema.default({ disable_thinking_on_serve: false }),
  traits: architectureTraitsSchema.default({}),
}).strict();
export type ModelFamilyProfile = z.infer<typeof modelFamilyProfileSchema>;

const trainingDefaultsSchema = z.object({
  model_loader: modelLoaderSchema,
  learning_rate: z.number().positive(),
  per_device_batch_size: z.number().int().positive(),
  gradient_accumulation_steps: z.number().int().positive(),
  lora_rank: z.number().int().positive(),
  lora_alpha: z.number().int().positive(),
  lora_dropout: z.number().min(0).max(1),
  max_seq_length: z.number().int().positive(),
  lora_target_modules: loraTargetModulesSchema,
  gradient_checkpointing: z.boolean(),
}).strict();

const uncertifiedDefaultsSchema = trainingDefaultsSchema.extend({
  family: z.string().min(1),
}).strict();

const memoryProfileGibSchema = z.object({
  disk: z.number().positive(),
  inference: z.number().positive(),
  train: z.number().positive(),
  spark_class: z.boolean(),
}).strict();

export const configContractSchema = z.object({
  model_types: z.array(z.string().min(1)).min(1),
  repo_model_type: z.string().min(1),
  architectures: z.array(z.string().min(1)).min(1),
  text_config_field: z.string().min(1).optional(),
  expected_fields: z.record(z.string(), z.unknown()),
}).strict();
export type ModelConfigContract = z.infer<typeof configContractSchema>;

export const certifiedModelProfileSchema = z.object({
  id: z.string().min(1),
  family: z.string().min(1),
  revision: z.string().regex(/^[0-9a-f]{40}$/i),
  training: trainingDefaultsSchema,
  memory_gib: memoryProfileGibSchema,
  config_contract: configContractSchema,
  serving: servingProfileSchema.optional(),
  chat_template_kwargs: z.record(z.string(), z.unknown()).optional(),
}).strict();
export type CertifiedModelProfile = z.infer<typeof certifiedModelProfileSchema>;

export const modelProfileRegistrySchema = z.object({
  schema_version: z.literal(1),
  uncertified_defaults: uncertifiedDefaultsSchema,
  families: z.record(z.string(), modelFamilyProfileSchema),
  certified_models: z.array(certifiedModelProfileSchema).min(1),
}).strict().superRefine((registry, context) => {
  for (const [index, model] of registry.certified_models.entries()) {
    if (!(model.family in registry.families)) {
      context.addIssue({
        code: z.ZodIssueCode.custom,
        path: ["certified_models", index, "family"],
        message: `Certified model ${model.id} references unknown family "${model.family}"`,
      });
    }
  }
});
export type ModelProfileRegistry = z.infer<typeof modelProfileRegistrySchema>;

export function modelProfilesPath(): string {
  return join(localRuntimePackageRoot(import.meta.url), "training/adapter/src/model_profiles.json");
}

export function loadModelProfileRegistry(path = modelProfilesPath()): ModelProfileRegistry {
  const raw = JSON.parse(readFileSync(path, "utf8")) as unknown;
  return modelProfileRegistrySchema.parse(raw);
}

/** Shared declarative model & architecture profile registry. */
export const MODEL_PROFILE_REGISTRY: ModelProfileRegistry = loadModelProfileRegistry();

/** Look up an architecture family profile by its HF config.json `model_type`. */
export function resolveFamilyByModelType(
  modelType: string,
  registry: ModelProfileRegistry = MODEL_PROFILE_REGISTRY,
): { family: string; profile: ModelFamilyProfile } | undefined {
  const normalized = modelType.trim().toLowerCase();
  for (const [family, profile] of Object.entries(registry.families)) {
    if (profile.model_types.some((candidate) => candidate.toLowerCase() === normalized)) {
      return { family, profile };
    }
  }
  return undefined;
}
