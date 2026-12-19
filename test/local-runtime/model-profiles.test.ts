import assert from "node:assert/strict";
import { test } from "node:test";
import {
  MODEL_PROFILE_REGISTRY,
  modelProfileRegistrySchema,
  resolveFamilyByModelType,
} from "../../src/local-runtime/model-profiles.js";
import { ADAPTER_MEMORY_PROFILES } from "../../src/local-runtime/capability-profiles.js";
import { fineTuneRunRequestSchema } from "../../src/local-runtime/contracts.js";
import { TRAINING_MODELS } from "../../src/local-runtime/model-registry.js";
import { buildTrainingHyperparameters } from "../../src/local-runtime/process-training.js";

test("declarative model profile registry drives training models and memory profiles", () => {
  assert.equal(
    TRAINING_MODELS.length,
    MODEL_PROFILE_REGISTRY.certified_models.length,
  );
  assert.equal(
    ADAPTER_MEMORY_PROFILES.length,
    MODEL_PROFILE_REGISTRY.certified_models.length,
  );
  for (const certified of MODEL_PROFILE_REGISTRY.certified_models) {
    assert.ok(TRAINING_MODELS.some((item) => item.id === certified.id));
    assert.ok(ADAPTER_MEMORY_PROFILES.some((item) => item.id === certified.id));
  }
});

test("resolves registered novel architecture families such as inkling2 by model_type", () => {
  const resolved = resolveFamilyByModelType("inkling2");
  assert.ok(resolved);
  assert.equal(resolved.family, "inkling2");
  assert.equal(resolved.profile.model_loader, "multimodal_lm");
  assert.deepEqual(resolved.profile.chat_template_kwargs, { reasoning_effort: "none" });
  assert.equal(resolved.profile.traits.looped_layers, true);
  assert.equal(resolved.profile.traits.fused_moe_experts, true);
});

test("declarative registry schema validates new architecture families with zero code changes", () => {
  const extended = modelProfileRegistrySchema.parse({
    ...MODEL_PROFILE_REGISTRY,
    families: {
      ...MODEL_PROFILE_REGISTRY.families,
      future_loop_v3: {
        model_types: ["future_loop_v3"],
        model_loader: "multimodal_lm",
        chat_template_kwargs: { reasoning_effort: "none" },
        lora_target_modules: ["q_proj", "v_proj"],
        gradient_checkpointing: true,
        max_seq_length: 4096,
        serving: { disable_thinking_on_serve: false },
        traits: { looped_layers: true, fused_moe_experts: true },
      },
    },
  });
  const resolved = resolveFamilyByModelType("future_loop_v3", extended);
  assert.ok(resolved);
  assert.equal(resolved.family, "future_loop_v3");
  assert.equal(resolved.profile.model_loader, "multimodal_lm");
  assert.deepEqual(resolved.profile.lora_target_modules, ["q_proj", "v_proj"]);
});

test("spec hyperparameters can override model_loader and lora_target_modules for new models", () => {
  const sha = "0123456789abcdef0123456789abcdef01234567";
  const request = fineTuneRunRequestSchema.parse({
    run_id: "77777777-7777-4777-8777-777777777777",
    user_id: "local-user",
    behavior_spec_id: "88888888-8888-4888-8888-888888888888",
    run_number: 1,
    spec_snapshot: {
      name: "Inkling 2 Mini experiment",
      base_model: "thinkingmachines/Inkling-2-Mini",
      examples: [{ input: "hello", output: "hi" }],
    },
    hyperparameters: {
      base_model_revision: sha,
      model_loader: "multimodal_lm",
      lora_target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
  });

  const hp = buildTrainingHyperparameters(request, { baseModelRevision: sha });
  assert.equal(hp.base_model, "thinkingmachines/Inkling-2-Mini");
  assert.equal(hp.model_loader, "multimodal_lm");
  assert.equal(hp.lora_target_modules, "q_proj,k_proj,v_proj,o_proj");
  assert.equal(hp.base_model_revision, sha);
});
