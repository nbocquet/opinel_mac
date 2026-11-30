"""Regressions for the dependency vulnerabilities found before publication."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers absent")
class DependencySecurityTests(unittest.TestCase):
    def test_tokenizer_template_cannot_escape_save_directory(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            unk_token="[UNK]")
        tokenizer.chat_template = {"../../ESCAPED": "synthetic security test"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            try:
                tokenizer.save_pretrained(root / "output")
            except ValueError:
                pass  # Rejecting the invalid name is also a safe outcome.
            self.assertFalse((root / "ESCAPED.jinja").exists())
            for filename in root.rglob("*.jinja"):
                self.assertTrue(filename.is_relative_to(root / "output"))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch absent")
    def test_custom_generation_refuses_untrusted_code_before_download(self):
        from transformers.generation.utils import GenerationMixin
        with patch("transformers.generation.utils.has_file", return_value=True), \
                patch("transformers.generation.utils.get_cached_module_file") as download:
            with self.assertRaises(ValueError):
                GenerationMixin().load_custom_generate(
                    "synthetic/untrusted-model", trust_remote_code=False)
            download.assert_not_called()
