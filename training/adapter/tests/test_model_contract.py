from __future__ import annotations

import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from pathlib import Path
from types import SimpleNamespace


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_contract import (
    CERTIFIED_BASE_MODEL,
    MUSE_GLIMMER_BASE_MODEL,
    MUSE_GLIMMER_BASE_MODEL_REVISION,
    NEMOTRON_BASE_MODEL,
    NEMOTRON_BASE_MODEL_REVISION,
    QWEN_BASE_MODEL_REVISION,
    assert_certified_base_model,
    assert_certified_base_model_revision,
    assert_certified_model_config,
    chat_template_kwargs,
    cuda_model_load_device_map,
    check_weight_storage,
    parse_lora_target_modules,
    uncertified_load_kwargs,
)


class ModelContractTests(unittest.TestCase):
    def test_sizes_local_shards_for_bf16_before_model_loading(self):
        import torch
        from safetensors.torch import save_file
        guard = Mock()
        with TemporaryDirectory() as directory:
            for index in (1, 2):
                path = Path(directory) / f"model-{index:05d}-of-00002.safetensors"
                save_file({"weight": torch.zeros(10, 20, dtype=torch.float32)}, str(path))
            check_weight_storage(guard, directory, None)
            guard.plan.assert_called_once_with(1, 800, 0)

    def test_cuda_loading_stages_integrated_devices_on_cpu(self) -> None:
        for integrated, expected in [(True, None), (False, {"": 2})]:
            runtime = SimpleNamespace(cuda=SimpleNamespace(
                current_device=lambda: 2,
                get_device_properties=lambda index: SimpleNamespace(is_integrated=integrated),
            ))
            self.assertEqual(cuda_model_load_device_map(runtime), expected)

    def setUp(self) -> None:
        self.config = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 2048,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "intermediate_size": 6144,
                "vocab_size": 248320,
            },
        }

    def test_accepts_the_certified_2b_architecture(self) -> None:
        assert_certified_model_config(self.config)
        assert_certified_model_config(self.config["text_config"])

    def test_config_validation_is_bound_to_the_requested_model_family(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match requested base model"):
            assert_certified_model_config(self.config, expected_model_id=NEMOTRON_BASE_MODEL)

        nemotron = {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "intermediate_size": 1856,
            "vocab_size": 131072,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 262144,
        }
        with self.assertRaisesRegex(ValueError, "does not match requested base model"):
            assert_certified_model_config(nemotron, expected_model_id="Qwen/Qwen3.5-2B")

    def test_rejects_a_larger_same_family_snapshot(self) -> None:
        larger = {
            **self.config,
            "text_config": {
                **self.config["text_config"],
                "hidden_size": 2560,
            },
        }
        with self.assertRaisesRegex(ValueError, "Qwen/Qwen3.5-2B"):
            assert_certified_model_config(larger)

    def test_accepts_only_the_released_nemotron_lightning_architecture(self) -> None:
        config = {
            "architectures": ["NemotronHForCausalLM"],
            "model_type": "nemotron_h",
            "hidden_size": 2688,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "intermediate_size": 1856,
            "vocab_size": 131072,
            "n_routed_experts": 128,
            "num_experts_per_tok": 6,
            "num_nextn_predict_layers": 1,
            "max_position_embeddings": 262144,
        }
        assert_certified_model_config(config)
        with self.assertRaisesRegex(ValueError, "Nemotron-3.5-Lightning-30B-A3B-BF16"):
            assert_certified_model_config({**config, "n_routed_experts": 64})

    def test_accepts_only_the_released_muse_glimmer_text_tower(self) -> None:
        config = {
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "intermediate_size": 19968,
                "vocab_size": 202048,
            },
        }
        assert_certified_model_config(config)
        assert_certified_model_config(config["text_config"])
        with self.assertRaisesRegex(ValueError, MUSE_GLIMMER_BASE_MODEL):
            assert_certified_model_config({
                **config,
                "text_config": {**config["text_config"], "hidden_size": 6784},
            })
        with self.assertRaisesRegex(ValueError, "does not match requested base model"):
            assert_certified_model_config(config, expected_model_id="Qwen/Qwen3.5-2B")

    def test_parses_model_specific_lora_targets(self) -> None:
        self.assertEqual(parse_lora_target_modules("all-linear"), "all-linear")
        self.assertEqual(
            parse_lora_target_modules("q_proj,k_proj,v_proj,o_proj,in_proj,out_proj"),
            ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"],
        )
        with self.assertRaisesRegex(ValueError, "LoRA target modules"):
            parse_lora_target_modules("q_proj,,o_proj")

    def test_nemotron_uses_non_thinking_chat_rendering_for_task_specialization(self) -> None:
        self.assertEqual(chat_template_kwargs(NEMOTRON_BASE_MODEL), {"enable_thinking": False})
        self.assertEqual(chat_template_kwargs("Qwen/Qwen3.5-4B"), {"enable_thinking": False})
        self.assertEqual(chat_template_kwargs("Qwen/Qwen3.5-9B"), {"enable_thinking": False})
        self.assertEqual(chat_template_kwargs("Qwen/Qwen3.8-27B"), {"enable_thinking": False})
        self.assertEqual(chat_template_kwargs("google/gemma-4-12B-it"), {"enable_thinking": True})
        self.assertEqual(chat_template_kwargs("google/gemma-4-26B-A4B-it"), {"enable_thinking": True})
        self.assertEqual(chat_template_kwargs("Qwen/Qwen3.5-2B"), {})
        self.assertEqual(chat_template_kwargs("google/gemma-4-E4B-it"), {})
        self.assertEqual(chat_template_kwargs("openai/gpt-oss-20b"), {})

    def test_nemotron_pins_and_asserts_the_certified_revision(self) -> None:
        assert_certified_base_model_revision(NEMOTRON_BASE_MODEL, NEMOTRON_BASE_MODEL_REVISION)
        with self.assertRaisesRegex(ValueError, "base model revision is required"):
            assert_certified_base_model_revision(NEMOTRON_BASE_MODEL, None)
        with self.assertRaisesRegex(ValueError, NEMOTRON_BASE_MODEL_REVISION):
            assert_certified_base_model_revision(NEMOTRON_BASE_MODEL, "deadbeef" * 5)

    def test_revision_assertion_pins_the_qwen_model(self) -> None:
        assert_certified_base_model_revision(CERTIFIED_BASE_MODEL, QWEN_BASE_MODEL_REVISION)
        with self.assertRaisesRegex(ValueError, "base model revision is required"):
            assert_certified_base_model_revision(CERTIFIED_BASE_MODEL, None)
        with self.assertRaisesRegex(ValueError, QWEN_BASE_MODEL_REVISION):
            assert_certified_base_model_revision(CERTIFIED_BASE_MODEL, "any-revision")

    def test_revision_assertion_pins_the_muse_glimmer_model(self) -> None:
        assert_certified_base_model_revision(MUSE_GLIMMER_BASE_MODEL, MUSE_GLIMMER_BASE_MODEL_REVISION)
        with self.assertRaisesRegex(ValueError, "base model revision is required"):
            assert_certified_base_model_revision(MUSE_GLIMMER_BASE_MODEL, None)
        with self.assertRaisesRegex(ValueError, MUSE_GLIMMER_BASE_MODEL_REVISION):
            assert_certified_base_model_revision(MUSE_GLIMMER_BASE_MODEL, "deadbeef" * 5)

    def test_accepts_all_tier_a_certified_models_and_rejects_mismatches(self) -> None:
        from model_contract import (
            CERTIFIED_ARCHITECTURES,
            CERTIFIED_BASE_MODEL_REVISIONS,
        )
        for spec in CERTIFIED_ARCHITECTURES:
            model_id = spec["model_id"]
            rev = CERTIFIED_BASE_MODEL_REVISIONS[model_id]
            assert_certified_base_model(model_id)
            assert_certified_base_model_revision(model_id, rev)
            if spec["nested_text_config"]:
                cfg = {
                    "architectures": [spec["architecture"]],
                    "model_type": spec["model_type"],
                    "text_config": dict(spec["fields"]),
                }
                assert_certified_model_config(cfg)
                assert_certified_model_config(cfg, expected_model_id=model_id)
                assert_certified_model_config(cfg["text_config"], expected_model_id=model_id)
            else:
                cfg = {
                    "architectures": [spec["architecture"]],
                    "model_type": spec["model_type"],
                    **spec["fields"],
                }
                assert_certified_model_config(cfg)
                assert_certified_model_config(cfg, expected_model_id=model_id)

        # Same-family cross-model rejection (Qwen3.5-4B config paired with Qwen3.5-2B request).
        qwen4b = {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 2560,
                "num_hidden_layers": 32,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "intermediate_size": 9216,
                "vocab_size": 248320,
            },
        }
        with self.assertRaisesRegex(ValueError, "does not match requested base model"):
            assert_certified_model_config(qwen4b, expected_model_id=CERTIFIED_BASE_MODEL)


    def test_uncertified_repo_requires_a_pinned_commit_and_safetensors(self) -> None:
        model = "mistralai/Mistral-7B-Instruct-v0.3"
        sha = "0123456789abcdef0123456789abcdef01234567"
        assert_certified_base_model(model)
        with self.assertRaisesRegex(ValueError, "Hugging Face repo id"):
            assert_certified_base_model("not a repo")
        assert_certified_base_model_revision(model, sha)
        assert_certified_base_model_revision(model, None, local_source=True)
        with self.assertRaisesRegex(ValueError, "40-character commit SHA"):
            assert_certified_base_model_revision(model, None)
        with self.assertRaisesRegex(ValueError, "40-character commit SHA"):
            assert_certified_base_model_revision(model, "main")
        assert_certified_model_config({"model_type": "mistral"}, expected_model_id=model)
        with self.assertRaisesRegex(ValueError, "not a certified"):
            assert_certified_model_config({"model_type": "mistral"})
        self.assertEqual(uncertified_load_kwargs(model), {"use_safetensors": True})
        self.assertEqual(uncertified_load_kwargs(CERTIFIED_BASE_MODEL), {})


if __name__ == "__main__":
    unittest.main()
