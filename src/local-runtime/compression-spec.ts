import { z } from "zod";
import { defaultBaseModelRevision } from "./model-registry.js";

const MUSE = "meta-models/Muse-Glimmer-1.5-30B";
const MUSE_REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";

// Version 1 is the fixed paired Spark protocol. No executable code, external
// paths or arbitrary model repositories can be supplied by a shared spec.
export const compressionSpecSchema = z.strictObject({
  engine: z.literal("compression"),
  version: z.literal(1),
  name: z.string().trim().min(1).max(128),
  base_model: z.enum(["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", MUSE]),
  revision: z.string().regex(/^[0-9a-f]{40}$/),
  quantization: z.enum(["int4", "int4-ternary-up", "q4_k_m"]),
  distillation: z.strictObject({
    dataset: z.literal("mlabonne/harmless_alpaca"),
    rank: z.number().int().min(1).max(32),
    steps: z.number().int().min(1).max(256),
    learning_rate: z.number().positive().max(0.01),
  }).nullable(),
  evaluation: z.strictObject({
    suites: z.tuple([z.literal("arc_challenge"), z.literal("winogrande"), z.literal("hellaswag"), z.literal("mmlu")]),
    generated: z.literal("muse-512").optional(),
    examples_per_suite: z.number().int().min(16).max(250),
    seeds: z.tuple([z.literal(42), z.literal(2026)]),
  }),
}).refine(spec => !spec.evaluation.generated || spec.base_model === MUSE, {
  path: ["evaluation", "generated"], message: "The generated test requires Muse Glimmer 1.5.",
}).refine(spec => spec.revision === (spec.base_model === MUSE ? MUSE_REVISION : defaultBaseModelRevision(spec.base_model)), {
  path: ["revision"], message: "Compression requires the pinned revision for this base model.",
}).refine(spec => spec.quantization !== "q4_k_m" || spec.base_model === MUSE, {
  message: "Q4_K_M compression requires Muse Glimmer 1.5.",
}).refine(spec => spec.base_model !== MUSE || (spec.quantization !== "int4-ternary-up" && spec.distillation === null), {
  message: "Muse Glimmer 1.5 requires INT4 or Q4_K_M with distillation set to null.",
});

export type CompressionSpec = z.infer<typeof compressionSpecSchema>;

export function isCompressionSpec(value: unknown): boolean {
  return !!value && typeof value === "object" && "engine" in value && value.engine === "compression";
}
