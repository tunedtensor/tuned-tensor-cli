import { z } from "zod";
import { defaultBaseModelRevision } from "./model-registry.js";

// Version 1 is the fixed paired Spark protocol. No executable code, external
// paths or arbitrary model repositories can be supplied by a shared spec.
export const compressionSpecSchema = z.strictObject({
  engine: z.literal("compression"),
  version: z.literal(1),
  name: z.string().trim().min(1).max(128),
  base_model: z.enum(["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]),
  revision: z.string().regex(/^[0-9a-f]{40}$/),
  quantization: z.enum(["int4", "int4-ternary-up"]),
  distillation: z.strictObject({
    dataset: z.literal("mlabonne/harmless_alpaca"),
    rank: z.number().int().min(1).max(32),
    steps: z.number().int().min(1).max(256),
    learning_rate: z.number().positive().max(0.01),
  }).nullable(),
  evaluation: z.strictObject({
    suites: z.tuple([z.literal("arc_challenge"), z.literal("winogrande"), z.literal("hellaswag"), z.literal("mmlu")]),
    examples_per_suite: z.number().int().min(16).max(250),
    seeds: z.tuple([z.literal(42), z.literal(2026)]),
  }),
}).refine(spec => spec.revision === defaultBaseModelRevision(spec.base_model), {
  path: ["revision"], message: "Compression requires the certified revision for this base model.",
});

export type CompressionSpec = z.infer<typeof compressionSpecSchema>;

export function isCompressionSpec(value: unknown): boolean {
  return !!value && typeof value === "object" && "engine" in value && value.engine === "compression";
}
