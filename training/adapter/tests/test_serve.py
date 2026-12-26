from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import serve


class UpstreamLaunchTests(unittest.TestCase):

    def test_wrapped_template_uses_original_content_format(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            native = "{% for message in messages %}{{ 'text:' + message.content }}{% endfor %}"
            (source / "chat_template.jinja").write_text(native)
            for content_format in ("string", "openai"):
                detector = Mock(return_value=content_format)
                with patch.dict(sys.modules, {"vllm.renderers.hf": SimpleNamespace(_detect_content_format=detector)}):
                    with patch.dict(os.environ, {"TT_BASE_MODEL": "example/model", "TT_MODEL_NAME": "base", "TT_SYSTEM_PROMPT": "Owner instructions"}, clear=True):
                        args = serve.build_vllm_args(str(source), None, source)
                    detector.assert_called_once_with(native, default="string")
                    detector.reset_mock()
                    serve.pin_native_content_format(args, str(source))
                detector.assert_called_once_with(native, default="string")
                self.assertEqual(args[args.index("--chat-template-content-format") + 1], content_format)
                self.assertEqual(args[args.index("--load-format") + 1], "safetensors")

    def test_native_templates_render_owner_and_client_context(self):
        from jinja2 import Environment
        from types import SimpleNamespace
        from unittest.mock import Mock
        templates = {
            "string": "{% for message in messages %}{{ message.role }}:{{ message.content }}|{% endfor %}",
            "openai": "{% for message in messages %}{{ message.role }}:{% for part in message.content %}{% if part.type == 'text' %}{{ part.text }}{% endif %}{% endfor %}|{% endfor %}",
        }
        owner = 'Owner: {{ dangerous }} "quoted"'
        for content_format, native in templates.items():
            for client_parts in (False, True):
                with self.subTest(content_format=content_format, client_parts=client_parts), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "chat_template.jinja").write_text(native)
                    detector = Mock(return_value=content_format)
                    with patch.dict(sys.modules, {"vllm.renderers.hf": SimpleNamespace(_detect_content_format=detector)}), patch.dict(os.environ, {
                        "TT_BASE_MODEL": "example/model", "TT_MODEL_NAME": "base", "TT_SYSTEM_PROMPT": owner,
                    }, clear=True):
                        args = serve.build_vllm_args(str(root), None, root)
                        serve.pin_native_content_format(args, str(root))
                    client = [{"type": "text", "text": "First context"}, {"type": "text", "text": "Second context"}] if client_parts else "First context\n\nSecond context"
                    user = [{"type": "text", "text": "HELLO"}] if content_format == "openai" else "HELLO"
                    history = [{"role": "system", "content": client}, {"role": "user", "content": user}]
                    wrapped = Path(args[args.index("--chat-template") + 1]).read_text()
                    rendered = Environment().from_string(wrapped).render(messages=history)
                    self.assertEqual(rendered, "system:" + owner + "\n\nFirst context\n\nSecond context|user:HELLO|")
                    self.assertEqual(args[args.index("--chat-template-content-format") + 1], content_format)
                    self.assertEqual((root / "chat_template.jinja").read_text(), native)

    def test_auth_covers_upstream_admin_routes_not_only_v1(self):
        import asyncio
        calls = []
        async def app(scope, receive, send):
            calls.append(scope["path"])
        async def receive():
            return {"type": "http.request"}
        async def exercise():
            with patch.dict(os.environ, {"TT_API_KEY": "fixture-token"}):
                middleware = serve.BearerAuthMiddleware(app)
            for path in ("/health", "/tokenize", "/sleep", "/v1/models"):
                for auth in (False, True):
                    sent = []
                    async def send(message):
                        sent.append(message)
                    scope = {"type": "http", "path": path, "headers": [(b"authorization", b"bearer fixture-token")] if auth else []}
                    await middleware(scope, receive, send)
                    if auth:
                        self.assertEqual(calls[-1], path)
                    else:
                        self.assertEqual(sent[0]["status"], 401)
            self.assertEqual(len(calls), 4)
        asyncio.run(exercise())


    def test_foundation_uses_plain_vllm_without_lora_or_tool_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TT_BASE_MODEL": "foundation", "TT_MODEL_NAME": "foundation",
                                        "TT_CONTEXT_LENGTH": "128"}, clear=True):
                args = serve.build_vllm_args(tmp, None, Path(tmp))
            self.assertNotIn("--enable-lora", args)
            self.assertNotIn("--tool-call-parser", args)
            self.assertEqual(args[args.index("--max-model-len") + 1], "128")

    def test_larger_models_use_their_upstream_tool_parsers(self):
        for model, parser, disable_thinking in [
            ("Qwen/Qwen3.5-4B", "qwen3_xml", True),
            ("Qwen/Qwen3.5-9B", "qwen3_xml", True),
            ("Qwen/Qwen3.8-27B", "qwen3_xml", True),
            ("google/gemma-4-E4B-it", "gemma4", True),
            ("google/gemma-4-12B-it", "gemma4", True),
            ("google/gemma-4-26B-A4B-it", "gemma4", True),
            ("openai/gpt-oss-20b", "openai", False),
            ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "qwen3_coder", True),
            ("meta-models/Muse-Glimmer-30B", "muse_glimmer", False),
        ]:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                with patch.dict(os.environ, {"TT_BASE_MODEL": model, "TT_MODEL_NAME": "base"}, clear=True):
                    args = serve.build_vllm_args("/verified/snapshot", None, Path(tmp))
                self.assertEqual(args[args.index("--tool-call-parser") + 1], parser)
                self.assertIn("--enable-auto-tool-choice", args)
                if disable_thinking:
                    self.assertIn("--default-chat-template-kwargs", args)
                else:
                    self.assertNotIn("--default-chat-template-kwargs", args)

    def test_launch_uses_upstream_server_and_native_qwen_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {
                "TT_BASE_MODEL": "Qwen/Qwen3.5-2B",
                "TT_BASE_MODEL_REVISION": "15852e8c16360a2fea060d615a32b45270f8a8fc",
                "TT_MODEL_NAME": "base:Qwen/Qwen3.5-2B",
                "TT_HOST": "127.0.0.1", "TT_PORT": "8123",
                "TT_MAX_TOKENS": "128", "TT_MAX_CONCURRENT_REQUESTS": "2",
            }, clear=True):
                args = serve.build_vllm_args("/verified/snapshot", None, Path(tmp))
        self.assertEqual(args[:2], ["serve", "/verified/snapshot"])
        self.assertEqual(args[args.index("--served-model-name") + 1], "base:Qwen/Qwen3.5-2B")
        self.assertEqual(args[args.index("--tool-call-parser") + 1], "qwen3_xml")
        self.assertIn("--enable-auto-tool-choice", args)
        self.assertIn("--language-model-only", args)
        self.assertIn("--generation-config", args)
        self.assertNotIn("--trust-remote-code", args)
        self.assertIn("--no-enable-log-requests", args)
        self.assertNotIn("--enable-lora", args)

    def test_adapter_is_registered_alongside_base_with_serving_layout(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "r": 16, "base_model_name_or_path": "Qwen/Qwen3.5-2B"
            }))
            with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_MODEL_NAME": "local-tuned"}, clear=True), patch.object(serve, "prepare_serving_adapter", return_value="/prepared/adapter") as prepare:
                args = serve.build_vllm_args("/verified/snapshot", str(adapter), root)
            prepare.assert_called_once_with(str(adapter), root)
            self.assertEqual(args[args.index("--served-model-name") + 1], "base:Qwen/Qwen3.5-2B")
            self.assertEqual(json.loads(args[args.index("--lora-modules") + 1]), {
                "name": "local-tuned", "path": "/prepared/adapter", "base_model_name": "base:Qwen/Qwen3.5-2B"
            })
            self.assertEqual(args[args.index("--max-lora-rank") + 1], "16")

    def test_qwen_serving_maps_text_lora_without_changing_values_or_source(self):
        try:
            import torch
            from safetensors.torch import load_file, save_file
            from safetensors import safe_open
        except ImportError:
            self.skipTest("Run in the locked training/adapter runtime for tensor conversion coverage")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "original"
            source.mkdir()
            keys = ["base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight",
                    "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight"]
            weights = {key: torch.arange(6, dtype=torch.bfloat16).reshape(2, 3) for key in keys}
            path = source / "adapter_model.safetensors"
            save_file(weights, str(path), metadata={"format": "pt"})
            original = path.read_bytes()
            (source / "adapter_config.json").write_text('{"r":16}')
            with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B"}, clear=True):
                prepared = Path(serve.prepare_serving_adapter(str(source), root))
                # Already conditional adapters do not get a second prefix.
                self.assertEqual(serve.prepare_serving_adapter(str(prepared), root), str(prepared))
            mapped = load_file(str(prepared / "adapter_model.safetensors"))
            self.assertEqual(len(mapped), len(weights))
            for key, value in weights.items():
                self.assertTrue(torch.equal(mapped[key.replace("model.layers.", "model.language_model.layers.")], value))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual((prepared / "adapter_config.json").read_bytes(), (source / "adapter_config.json").read_bytes())
            with safe_open(str(prepared / "adapter_model.safetensors"), framework="pt") as result:
                self.assertEqual(result.metadata(), {"format": "pt"})

    def test_other_models_keep_original_adapter(self):
        with patch.dict(os.environ, {"TT_BASE_MODEL": "meta-models/Muse-Glimmer-30B"}, clear=True):
            self.assertEqual(serve.prepare_serving_adapter("/adapter", Path("/unused")), "/adapter")

    def test_owner_prompt_is_literal_and_tool_history_is_preserved(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock
        try:
            from jinja2 import Environment
        except ImportError:
            self.skipTest("Template rendering is also exercised in the locked-runtime integration smoke")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "snapshot"
            source.mkdir()
            original = "{{ messages | tojson }}"
            (source / "chat_template.jinja").write_text(original)
            owner = 'Owner: {{ dangerous }} "quoted"'
            with patch.dict(sys.modules, {"vllm.renderers.hf": SimpleNamespace(_detect_content_format=Mock(return_value="string"))}), patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_MODEL_NAME": "base", "TT_SYSTEM_PROMPT": owner}, clear=True):
                args = serve.build_vllm_args(str(source), None, root)
            template = Path(args[args.index("--chat-template") + 1]).read_text()
            history = [{"role": "system", "content": "Client context"}, {"role": "user", "content": "hi"},
                {"role": "assistant", "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call1", "content": "result"}]
            messages = json.loads(Environment().from_string(template).render(messages=history))
            self.assertEqual(messages[0], {"role": "system", "content": owner + "\n\nClient context"})
            self.assertEqual(messages[1:], history[1:])
            history[0]["content"] = [{"type": "text", "text": "First context"}, {"type": "text", "text": "Second context"}]
            messages = json.loads(Environment().from_string(template).render(messages=history))
            self.assertEqual(messages[0], {"role": "system", "content": owner + "\n\nFirst context\n\nSecond context"})
            self.assertEqual(messages[1:], history[1:])
            self.assertEqual((source / "chat_template.jinja").read_text(), original)

    def test_bootstrap_delegates_to_vllm_and_keeps_credentials_out_of_argv(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        launched = []
        upstream = Mock(side_effect=lambda: launched.append(sys.argv.copy()))
        platform = Mock()
        with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_BASE_MODEL_REVISION": "15852e8c16360a2fea060d615a32b45270f8a8fc", "TT_MODEL_NAME": "base", "TT_PORT": "0", "TT_API_KEY": "fixture-secret"}, clear=True):
            with patch.object(serve, "prepare_model_source", return_value="/verified/snapshot"):
                with patch.dict(sys.modules, {
                    "vllm.entrypoints.cli.main": SimpleNamespace(main=upstream),
                    "vllm.platforms": SimpleNamespace(current_platform=platform),
                }):
                    for capability in [(12, 1), (12, 0), None]:
                        platform.get_device_capability.return_value = capability
                        serve.run_server()
            self.assertEqual(len(launched), 3)
            self.assertEqual(os.environ["VLLM_API_KEY"], "fixture-secret")
            for args in launched:
                self.assertNotIn("fixture-secret", " ".join(args))
            gb10, other, unknown = launched
            self.assertEqual(gb10[gb10.index("--attention-backend") + 1], "TRITON_ATTN")
            self.assertNotIn("--attention-backend", other)
            self.assertNotIn("--attention-backend", unknown)
        self.assertFalse(hasattr(serve, "Handler"), "TT must not retain a second HTTP server")

    def test_import_is_safe_without_runtime_or_environment(self):
        import subprocess
        subprocess.run([sys.executable, "-c", "import sys;sys.path.insert(0,sys.argv[1]);import serve;assert 'torch' not in sys.modules;assert 'vllm' not in sys.modules", str(Path(serve.__file__).parent)], env={"PATH": os.environ.get("PATH", "")}, check=True)

    def test_port_conflict_fails_before_model_preparation(self):
        import socket
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            with patch.dict(os.environ, {"TT_HOST": "127.0.0.1", "TT_PORT": str(listener.getsockname()[1])}):
                with patch.object(serve, "prepare_model_source") as prepare:
                    with self.assertRaises(OSError):
                        serve.run_server()
                    prepare.assert_not_called()

    def test_missing_explicit_snapshot_never_falls_back_to_hub(self):
        with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_BASE_MODEL_REVISION": "15852e8c16360a2fea060d615a32b45270f8a8fc", "TT_MODEL_SOURCE": "/nonexistent-tt-serving-snapshot"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Explicit serving snapshot"):
                serve.prepare_model_source()

    def test_revision_mismatch_fails_before_any_snapshot_lookup(self):
        with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_BASE_MODEL_REVISION": "wrong"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Serving base model revision must be"):
                serve.prepare_model_source()

    def test_adapter_identity_mismatch_is_rejected(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_config.json").write_text(json.dumps({"r": 16, "peft_type": "LORA", "base_model_name_or_path": "wrong-model"}))
            with patch.dict(os.environ, {"TT_BASE_MODEL": "Qwen/Qwen3.5-2B", "TT_MODEL_NAME": "tuned"}, clear=True):
                with self.assertRaisesRegex(ValueError, "adapter base"):
                    serve.build_vllm_args("/verified/snapshot", tmp, root)
