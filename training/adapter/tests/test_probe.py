from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_contract import (
    MODEL_PROFILES,
    chat_template_kwargs,
    resolve_auto_model_class,
    resolve_effective_model_loader,
    resolve_family_profile,
    serving_profile,
)
from probe import probe_model_directory


class FakeChatTokenizer:
    eos_token_id = 2
    chat_template = "fake-template"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs,
    ) -> str | list[int]:
        prefix = f"[kwargs={sorted(kwargs.items())}]"
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        rendered = prefix + "".join(parts)
        if tokenize:
            return [ord(ch) % 200 + 10 for ch in rendered]
        return rendered

    def __call__(self, text: str, *, add_special_tokens: bool = False, truncation: bool = False, max_length: int = 512):
        ids = [ord(ch) % 200 + 10 for ch in text[:max_length]]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class DeclarativeProfileAndProbeTests(unittest.TestCase):
    def test_resolves_inkling2_family_loader_and_chat_kwargs_from_config(self) -> None:
        config = {
            "model_type": "inkling2",
            "architectures": ["Inkling2ForMultimodalLM"],
        }
        family_name, family = resolve_family_profile(config=config)
        self.assertEqual(family_name, "inkling2")
        self.assertIsNotNone(family)
        self.assertEqual(
            resolve_effective_model_loader("auto", config=config),
            "multimodal_lm",
        )
        self.assertEqual(
            chat_template_kwargs("thinkingmachines/Inkling-2-Mini", config=config),
            {"reasoning_effort": "none"},
        )

    def test_auto_loader_dispatches_to_multimodal_lm_class(self) -> None:
        fake_transformers = SimpleNamespace(
            AutoModelForCausalLM=type("FakeCausalLM", (), {}),
            AutoModelForImageTextToText=type("FakeImageText", (), {}),
            AutoModelForMultimodalLM=type("FakeMultimodalLM", (), {}),
        )
        effective, cls = resolve_auto_model_class(
            "auto",
            config={"model_type": "inkling2", "architectures": ["Inkling2ForMultimodalLM"]},
            transformers_module=fake_transformers,
        )
        self.assertEqual(effective, "multimodal_lm")
        self.assertIs(cls, fake_transformers.AutoModelForMultimodalLM)

    def test_missing_multimodal_class_raises_clear_error(self) -> None:
        older_transformers = SimpleNamespace(
            AutoModelForCausalLM=type("FakeCausalLM", (), {}),
            AutoModelForImageTextToText=type("FakeImageText", (), {}),
        )
        with self.assertRaisesRegex(RuntimeError, "AutoModelForMultimodalLM"):
            resolve_auto_model_class(
                "multimodal_lm",
                transformers_module=older_transformers,
            )

    def test_extensibility_for_hypothetical_future_family_without_code_changes(self) -> None:
        custom_profiles = {
            **MODEL_PROFILES,
            "families": {
                **MODEL_PROFILES["families"],
                "future_loop_v3": {
                    "model_types": ["future_loop_v3"],
                    "model_loader": "multimodal_lm",
                    "chat_template_kwargs": {"thinking_mode": "off"},
                    "serving": {"tool_call_parser": "future_xml", "disable_thinking_on_serve": False},
                    "traits": {"looped_layers": True},
                },
            },
        }
        cfg = {"model_type": "future_loop_v3", "architectures": ["FutureLoopV3ForMultimodalLM"]}
        self.assertEqual(
            resolve_effective_model_loader("auto", config=cfg, profiles=custom_profiles),
            "multimodal_lm",
        )
        self.assertEqual(
            chat_template_kwargs("acme/Future-Loop-3B", config=cfg, profiles=custom_profiles),
            {"thinking_mode": "off"},
        )
        self.assertEqual(
            serving_profile("acme/Future-Loop-3B", config=cfg, profiles=custom_profiles),
            {"tool_call_parser": "future_xml", "disable_thinking_on_serve": False},
        )

    def test_probe_reports_remote_code_and_unknown_model_type_issues(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(
                json.dumps({
                    "model_type": "brand_new_unregistered_arch",
                    "architectures": ["BrandNewForCausalLM"],
                    "auto_map": {"AutoModelForCausalLM": "modeling_brandnew.BrandNewForCausalLM"},
                }),
                encoding="utf-8",
            )
            report = probe_model_directory(root, model_id="org/BrandNew-1B", tokenizer=FakeChatTokenizer())
            self.assertFalse(report["ok"])
            self.assertTrue(report["uses_remote_code"])
            self.assertEqual(report["effective_loader"], "causal_lm")
            self.assertTrue(any("auto_map" in issue for issue in report["issues"]))
            self.assertTrue(any("not registered" in issue for issue in report["issues"]))
            self.assertTrue(report["tokenizer"]["assistant_loss_mask_ok"])

    def test_probe_accepts_known_family_and_surfaces_looped_and_moe_warnings(self) -> None:
        fake_transformers = SimpleNamespace(
            AutoModelForCausalLM=type("FakeCausalLM", (), {}),
            AutoModelForImageTextToText=type("FakeImageText", (), {}),
            AutoModelForMultimodalLM=type("FakeMultimodalLM", (), {}),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use a model_type registered in installed transformers (llama) inside a custom family
            # to verify the full happy path including native transformers support + warnings.
            (root / "config.json").write_text(
                json.dumps({
                    "model_type": "llama",
                    "architectures": ["LlamaForCausalLM"],
                }),
                encoding="utf-8",
            )
            custom_profiles = {
                **MODEL_PROFILES,
                "families": {
                    **MODEL_PROFILES["families"],
                    "looped_llama_test": {
                        "model_types": ["llama"],
                        "model_loader": "causal_lm",
                        "chat_template_kwargs": {},
                        "traits": {"looped_layers": True, "fused_moe_experts": True},
                    },
                },
            }
            report = probe_model_directory(
                root,
                model_id="org/Looped-Llama-Test",
                tokenizer=FakeChatTokenizer(),
                transformers_module=fake_transformers,
                profiles=custom_profiles,
            )
            self.assertTrue(report["ok"], report["issues"])
            self.assertEqual(report["family"], "looped_llama_test")
            self.assertEqual(report["effective_loader"], "causal_lm")
            self.assertTrue(report["tokenizer"]["assistant_loss_mask_ok"])
            self.assertEqual(len(report["warnings"]), 2)


if __name__ == "__main__":
    unittest.main()
