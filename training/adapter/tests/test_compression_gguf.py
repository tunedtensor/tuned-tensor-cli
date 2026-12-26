import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import muse_gguf


class TestGgufComparison(unittest.TestCase):
    def test_prompt_tokens_and_label_ranking(self):
        result = {"tokens": [4], "truncated": False, "tokens_evaluated": 3}
        with patch.object(muse_gguf, "request", return_value=result) as call:
            self.assertEqual(muse_gguf.predict("local", [10, 11, 12], 1, [3, 4]), [4])
            payload = call.call_args.args[1]
            self.assertEqual(payload["prompt"], [10, 11, 12])
            self.assertEqual(payload["logit_bias"], [[3, 100.0], [4, 100.0]])
            for change in [{"tokens": [8]}, {"tokens": []}, {"truncated": True}, {"tokens_evaluated": 2}]:
                call.return_value = {**result, **change}
                with self.assertRaises(ValueError):
                    muse_gguf.predict("local", [10, 11, 12], 1, [3, 4])

    def test_context_limit(self):
        with self.assertRaisesRegex(ValueError, "truncate"):
            muse_gguf.predict("local", [1] * muse_gguf.CONTEXT, 1)

    @unittest.skipUnless(sys.platform == "linux", "Linux GGUF pipeline")
    def test_direct_chat_template_is_staged_separately(self):
        from tempfile import TemporaryDirectory
        from jinja2 import Template
        from quantize import muse_text_source

        with TemporaryDirectory() as tmp, patch("transformers.AutoTokenizer.from_pretrained") as loader:
            folder = Path(tmp)
            source = folder / "original"
            source.mkdir()
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                         "model.safetensors.index.json", "model.safetensors"):
                (source / name).touch()
            (source / "chat_template.jinja").write_text("original")
            loader.return_value.bos_token = "<bos>"
            loader.return_value.apply_chat_template.return_value = (
                "<bos>header TT_SYSTEM_INSERTION_POINT\n\nlow<|eot|>"
                "<|start|>user<|message|>test<|eot|><|start|>assistant"
            )
            staged = muse_text_source(source, folder)
            template = Template((staged / "chat_template.jinja").read_text())
            self.assertEqual((source / "chat_template.jinja").read_text(), "original")
            self.assertTrue((source / "model.safetensors").samefile(staged / "model.safetensors"))
            self.assertEqual(template.render(
                bos_token="<bos>", add_generation_prompt=True,
                messages=[{"role": "system", "content": "Tutor"}, {"role": "user", "content": "Hello"}]),
                "<bos>header Tutor\n\nlow<|eot|><|start|>user<|message|>Hello<|eot|><|start|>assistant to=user<|message|>")
