import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import {
  GEMMA_4_12B_REVISION,
  GEMMA_4_26B_A4B_REVISION,
  GEMMA_4_E4B_REVISION,
  GPT_OSS_20B_REVISION,
  MUSE_GLIMMER_BF16_REVISION,
  NEMOTRON_BF16_REVISION,
  QWEN_3_5_2B_REVISION,
  QWEN_3_5_4B_REVISION,
  QWEN_3_5_9B_REVISION,
  QWEN_3_8_27B_REVISION,
  assertCertifiedBaseModelConfig,
  assertUsableModelArtifact,
  canonicalizeTrainingModel,
  defaultBaseModelRevision,
  isCertifiedTrainingModel,
  resolveModelLoader,
  resolveRequestedBaseModelRevision,
  resolveTrainingModel,
  TRAINING_MODELS,
} from "../../src/local-runtime/model-registry.js";
import { ADAPTER_MEMORY_PROFILES } from "../../src/local-runtime/capability-profiles.js";

test("registry certifies the local Qwen, Gemma 4, GPT-OSS, Nemotron, and Muse Glimmer training paths", () => {
  assert.deepEqual(TRAINING_MODELS.map((model) => model.id), [
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.8-27B",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
    "google/gemma-4-26B-A4B-it",
    "openai/gpt-oss-20b",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "meta-models/Muse-Glimmer-30B",
  ]);
  assert.equal(canonicalizeTrainingModel(" qwen/QWEN3.5-2b "), "Qwen/Qwen3.5-2B");
  assert.equal(canonicalizeTrainingModel(" qwen/qwen3.8-27b "), "Qwen/Qwen3.8-27B");
  assert.equal(canonicalizeTrainingModel(" google/gemma-4-26b-a4b-it "), "google/gemma-4-26B-A4B-it");
  assert.equal(canonicalizeTrainingModel(" openai/GPT-OSS-20B "), "openai/gpt-oss-20b");
  assert.deepEqual(resolveTrainingModel("Qwen/Qwen3.5-2B"), {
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
  });
  assert.equal(
    canonicalizeTrainingModel(" NVIDIA/nvidia-nemotron-3.5-lightning-30b-a3b-bf16 "),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
  );
  assert.deepEqual(resolveTrainingModel("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"), {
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
    loraTargetModules: ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj"],
    gradientCheckpointing: true,
  });
  assert.equal(resolveTrainingModel("Qwen/Qwen3.5-4B").defaultRevision, QWEN_3_5_4B_REVISION);
  assert.equal(resolveTrainingModel("Qwen/Qwen3.5-9B").defaultRevision, QWEN_3_5_9B_REVISION);
  assert.equal(resolveTrainingModel("Qwen/Qwen3.8-27B").defaultRevision, QWEN_3_8_27B_REVISION);
  assert.equal(resolveTrainingModel("google/gemma-4-E4B-it").defaultRevision, GEMMA_4_E4B_REVISION);
  assert.equal(resolveTrainingModel("google/gemma-4-12B-it").defaultRevision, GEMMA_4_12B_REVISION);
  assert.equal(resolveTrainingModel("google/gemma-4-26B-A4B-it").defaultRevision, GEMMA_4_26B_A4B_REVISION);
  assert.equal(resolveTrainingModel("openai/gpt-oss-20b").defaultRevision, GPT_OSS_20B_REVISION);
  assert.deepEqual(
    ADAPTER_MEMORY_PROFILES.map((profile) => profile.id),
    TRAINING_MODELS.map((model) => model.id),
  );
});

test("certified config accepts all Tier A architectures and rejects cross-model mismatches", () => {
  const configs: Array<[string, Record<string, unknown>]> = [
    ["Qwen/Qwen3.5-4B", {
      architectures: ["Qwen3_5ForConditionalGeneration"],
      model_type: "qwen3_5",
      text_config: {
        model_type: "qwen3_5_text",
        hidden_size: 2560,
        num_hidden_layers: 32,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        intermediate_size: 9216,
        vocab_size: 248320,
      },
    }],
    ["Qwen/Qwen3.5-9B", {
      architectures: ["Qwen3_5ForConditionalGeneration"],
      model_type: "qwen3_5",
      text_config: {
        model_type: "qwen3_5_text",
        hidden_size: 4096,
        num_hidden_layers: 32,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        intermediate_size: 12288,
        vocab_size: 248320,
      },
    }],
    ["Qwen/Qwen3.8-27B", {
      architectures: ["Qwen3_5ForConditionalGeneration"],
      model_type: "qwen3_5",
      text_config: {
        model_type: "qwen3_5_text",
        hidden_size: 5120,
        num_hidden_layers: 64,
        num_attention_heads: 24,
        num_key_value_heads: 4,
        intermediate_size: 17408,
        vocab_size: 248320,
      },
    }],
    ["google/gemma-4-E4B-it", {
      architectures: ["Gemma4ForConditionalGeneration"],
      model_type: "gemma4",
      text_config: {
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
    }],
    ["google/gemma-4-12B-it", {
      architectures: ["Gemma4UnifiedForConditionalGeneration"],
      model_type: "gemma4_unified",
      text_config: {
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
    }],
    ["google/gemma-4-26B-A4B-it", {
      architectures: ["Gemma4ForConditionalGeneration"],
      model_type: "gemma4",
      text_config: {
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
    }],
    ["openai/gpt-oss-20b", {
      architectures: ["GptOssForCausalLM"],
      model_type: "gpt_oss",
      hidden_size: 2880,
      num_hidden_layers: 24,
      num_attention_heads: 64,
      num_key_value_heads: 8,
      intermediate_size: 2880,
      vocab_size: 201088,
      num_local_experts: 32,
      num_experts_per_tok: 4,
    }],
  ];

  for (const [modelId, cfg] of configs) {
    assert.doesNotThrow(() => assertCertifiedBaseModelConfig(cfg));
    assert.doesNotThrow(() => assertCertifiedBaseModelConfig(cfg, "config", modelId));
  }
  // Same-family cross-model rejection (Qwen3.5-4B snapshot paired with Qwen3.5-2B request).
  assert.throws(
    () => assertCertifiedBaseModelConfig(configs[0]![1], "config", "Qwen/Qwen3.5-2B"),
    /does not match requested base model/,
  );
  // Same-family cross-model rejection (Gemma 4 E4B paired with Gemma 4 26B-A4B request).
  assert.throws(
    () => assertCertifiedBaseModelConfig(configs[3]![1], "config", "google/gemma-4-26B-A4B-it"),
    /does not match requested base model/,
  );
});

test("certified config rejects a larger same-family Qwen snapshot", () => {
  const config = {
    architectures: ["Qwen3_5ForConditionalGeneration"],
    model_type: "qwen3_5",
    text_config: {
      model_type: "qwen3_5_text",
      hidden_size: 2048,
      num_hidden_layers: 24,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      intermediate_size: 6144,
      vocab_size: 248320,
    },
  };
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(config));
  assert.throws(
    () => assertCertifiedBaseModelConfig({
      ...config,
      text_config: { ...config.text_config, hidden_size: 2560 },
    }),
    /not a certified Qwen\/Qwen3\.5-2B/,
  );
  assert.throws(
    () => assertCertifiedBaseModelConfig({
      ...config,
      text_config: { ...config.text_config, hidden_size: 2560 },
    }, "base-model config.json", "Qwen/Qwen3.5-2B"),
    /certified Qwen\/Qwen3\.5-2B architecture/,
  );
});

test("certified config accepts only the released Nemotron 3.5 Lightning BF16 architecture", () => {
  const config = {
    architectures: ["NemotronHForCausalLM"],
    model_type: "nemotron_h",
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
  };
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(config));
  assert.throws(
    () => assertCertifiedBaseModelConfig({ ...config, n_routed_experts: 64 }),
    /Nemotron-3\.5-Lightning-30B-A3B-BF16 architecture/,
  );
});

test("Qwen, Nemotron, and Muse Glimmer are bound to reviewed immutable revisions", () => {
  assert.equal(
    resolveTrainingModel("Qwen/Qwen3.5-2B").defaultRevision,
    QWEN_3_5_2B_REVISION,
  );
  assert.equal(
    resolveTrainingModel("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16").defaultRevision,
    NEMOTRON_BF16_REVISION,
  );
  assert.equal(
    resolveTrainingModel("meta-models/Muse-Glimmer-30B").defaultRevision,
    MUSE_GLIMMER_BF16_REVISION,
  );
  assert.equal(
    defaultBaseModelRevision("Qwen/Qwen3.5-2B"),
    QWEN_3_5_2B_REVISION,
  );
  assert.equal(
    defaultBaseModelRevision("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    "ce38b6ab8b252b4b8ee7165b4605e93191cafd73",
  );
  assert.equal(
    defaultBaseModelRevision("meta-models/Muse-Glimmer-30B"),
    "a4e59da52a7bc87ae7251dd5545c0dd437c44b68",
  );
  assert.equal(
    resolveRequestedBaseModelRevision("Qwen/Qwen3.5-2B"),
    QWEN_3_5_2B_REVISION,
  );
  assert.equal(
    resolveRequestedBaseModelRevision("meta-models/Muse-Glimmer-30B"),
    MUSE_GLIMMER_BF16_REVISION,
  );
  assert.throws(
    () => resolveRequestedBaseModelRevision(
      "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ),
    /must use certified revision/,
  );
  assert.throws(
    () => resolveRequestedBaseModelRevision(
      "meta-models/Muse-Glimmer-30B",
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ),
    /must use certified revision/,
  );
  assert.throws(
    () => resolveRequestedBaseModelRevision(
      "Qwen/Qwen3.5-2B",
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ),
    /must use certified revision/,
  );
});

test("certified config rejects a same-family Qwen snapshot paired with a Nemotron request", () => {
  const qwen = {
    architectures: ["Qwen3_5ForConditionalGeneration"],
    model_type: "qwen3_5",
    text_config: {
      model_type: "qwen3_5_text",
      hidden_size: 2048,
      num_hidden_layers: 24,
      num_attention_heads: 8,
      num_key_value_heads: 2,
      intermediate_size: 6144,
      vocab_size: 248320,
    },
  };
  // Valid Qwen snapshot, but requested model is Nemotron -> rejected.
  assert.throws(
    () => assertCertifiedBaseModelConfig(
      qwen,
      "Local base-model config",
      "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    ),
    /does not match requested base model/,
  );
});

test("certified config rejects a Nemotron snapshot paired with a Qwen request", () => {
  const nemotron = {
    architectures: ["NemotronHForCausalLM"],
    model_type: "nemotron_h",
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
  };
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(nemotron));
  // Valid Nemotron snapshot, but requested model is Qwen -> rejected.
  assert.throws(
    () => assertCertifiedBaseModelConfig(
      nemotron,
      "Local base-model config",
      "Qwen/Qwen3.5-2B",
    ),
    /does not match requested base model/,
  );
  // Matching request accepted.
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(
    nemotron,
    "Local base-model config",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
  ));
});

test("certified config accepts only the released Muse Glimmer text tower", () => {
  const config = {
    architectures: ["MuseGlimmerForConditionalGeneration"],
    model_type: "muse_glimmer",
    text_config: {
      model_type: "muse_glimmer_text",
      hidden_size: 6656,
      num_hidden_layers: 52,
      num_attention_heads: 32,
      num_key_value_heads: 2,
      intermediate_size: 19968,
      vocab_size: 202048,
    },
  };
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(config));
  assert.throws(
    () => assertCertifiedBaseModelConfig({
      ...config,
      text_config: { ...config.text_config, hidden_size: 6784 },
    }),
    /Muse-Glimmer-30B architecture/,
  );
  // Cross-model rejection: a valid Muse Glimmer snapshot paired with a Qwen request.
  assert.throws(
    () => assertCertifiedBaseModelConfig(config, "Local base-model config", "Qwen/Qwen3.5-2B"),
    /does not match requested base model/,
  );
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig(
    config,
    "Local base-model config",
    "meta-models/Muse-Glimmer-30B",
  ));
});

test("Muse Glimmer loads through the image-text-to-text loader", () => {
  assert.equal(resolveModelLoader("meta-models/Muse-Glimmer-30B"), "image_text_to_text");
  assert.equal(resolveModelLoader("Qwen/Qwen3.5-2B"), "causal_lm");
  assert.equal(
    resolveModelLoader("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    "causal_lm",
  );
});

test("optimizer state cannot masquerade as a LoRA adapter", async () => {
  const root = await mkdtemp(join(tmpdir(), "tt-local-model-artifact-"));
  try {
    const model = join(root, "model");
    await mkdir(model);
    await writeFile(join(model, "optimizer.pt"), "optimizer state");
    await writeFile(join(model, "adapter_config.json"), "{}");
    await assert.rejects(
      assertUsableModelArtifact(model),
      /contains no non-empty adapter_model weights/,
    );
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("a LoRA artifact requires both adapter weights and configuration", async () => {
  const root = await mkdtemp(join(tmpdir(), "tt-local-model-artifact-"));
  try {
    const model = join(root, "model");
    await mkdir(model);
    await writeFile(join(model, "adapter_model.safetensors"), "weights");
    await assert.rejects(
      assertUsableModelArtifact(model),
      /adapter weights but no non-empty adapter_config\.json/,
    );

    await writeFile(join(model, "adapter_config.json"), "{}");
    const inspection = await assertUsableModelArtifact(model);
    assert.equal(inspection.adapter_weight_file_count, 1);
    assert.equal(inspection.adapter_weight_bytes, 7);
    assert.equal(inspection.has_adapter_config, true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("any Hugging Face repo trains as an uncertified causal LM only with a pinned revision", () => {
  const sha = "0123456789abcdef0123456789abcdef01234567";
  const model = resolveTrainingModel(" mistralai/Mistral-7B-Instruct-v0.3 ");
  assert.equal(model.id, "mistralai/Mistral-7B-Instruct-v0.3");
  assert.equal(model.family, "uncertified");
  assert.equal(model.modelLoader, "causal_lm");
  assert.equal(model.defaultRevision, undefined);
  assert.equal(isCertifiedTrainingModel(model.id), false);
  assert.equal(isCertifiedTrainingModel("qwen/qwen3.5-2b"), true);
  assert.equal(defaultBaseModelRevision(model.id), undefined);
  assert.throws(
    () => resolveRequestedBaseModelRevision(model.id),
    /not a TT-certified base model.*base_model_revision/,
  );
  assert.equal(resolveRequestedBaseModelRevision(model.id, sha), sha);
  // No reviewed architecture exists to compare an uncertified config against.
  assert.doesNotThrow(() => assertCertifiedBaseModelConfig({ model_type: "mistral" }, "config", model.id));
  assert.throws(() => assertCertifiedBaseModelConfig({ model_type: "mistral" }), /not a certified/);
  assert.throws(() => resolveTrainingModel("not a repo"), /Unsupported base model/);
});

test("an uncertified spec is valid only once it pins base_model_revision", async () => {
  const { localBehaviorSpecFileSchema } = await import("../../src/local-runtime/contracts.js");
  const spec = {
    name: "custom",
    base_model: "mistralai/Mistral-7B-Instruct-v0.3",
    examples: [{ input: "a", output: "b" }],
  };
  const missing = localBehaviorSpecFileSchema.safeParse(spec);
  assert.equal(missing.success, false);
  assert.match(JSON.stringify(missing.error?.issues), /base_model_revision/);
  const pinned = localBehaviorSpecFileSchema.safeParse({
    ...spec,
    hyperparameters: { base_model_revision: "0123456789ABCDEF0123456789abcdef01234567" },
  });
  assert.equal(pinned.success, true, JSON.stringify(pinned.error?.issues));
});
