"""Test vocab conversion for Unigram tokenizers published only as tokenizer.json.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_unigram.py' -v
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from conversion.llama import LlamaModel
from conversion.base import gguf


def _write_unigram_checkpoint(path: Path) -> None:
    vocab = [
        ["<|unk|>", 0.0],
        ["<|startoftext|>", 0.0],
        ["<|return|>", 0.0],
    ]
    for i in range(256):
        vocab.append([f"<0x{i:02X}>", 0.0])
    vocab.extend([
        ["\u2581", -1.0],
        ["\u2581hello", -2.0],
        ["hello", -3.0],
    ])

    added_tokens = [
        {"id": 0, "content": "<|unk|>", "special": True},
        {"id": 1, "content": "<|startoftext|>", "special": True},
        {"id": 2, "content": "<|return|>", "special": True},
    ]
    tokenizer = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^"}, "content": "\u2581"},
                {"type": "Replace", "pattern": {"Regex": " "}, "content": "\u2581"},
            ],
        },
        "pre_tokenizer": None,
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": vocab,
            "byte_fallback": True,
        },
    }
    hparams = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": len(vocab),
        "max_position_embeddings": 32,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    tokenizer_config = {
        "add_bos_token": True,
        "add_eos_token": False,
        "bos_token": "<|startoftext|>",
        "eos_token": "<|return|>",
        "unk_token": "<|unk|>",
        "added_tokens_decoder": {
            "0": {"content": "<|unk|>", "special": True},
            "1": {"content": "<|startoftext|>", "special": True},
            "2": {"content": "<|return|>", "special": True},
        },
    }

    (path / "config.json").write_text(json.dumps(hparams), encoding="utf-8")
    (path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")


class TestUnigramConversion(unittest.TestCase):
    def test_vocab_only_unigram_tokenizer_json(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            outfile = model_dir / "vocab.gguf"
            _write_unigram_checkpoint(model_dir)

            model = LlamaModel(model_dir, gguf.LlamaFileType.GUESSED, outfile)
            model.write_vocab()

            reader = gguf.GGUFReader(outfile)

            def field_contents(name: str):
                field = reader.get_field(name)
                self.assertIsNotNone(field)
                assert field is not None
                return field.contents()

            self.assertEqual(field_contents("tokenizer.ggml.model"), "t5")
            self.assertEqual(field_contents("tokenizer.ggml.pre"), "default")
            self.assertTrue(field_contents("tokenizer.ggml.add_space_prefix"))
            self.assertFalse(field_contents("tokenizer.ggml.remove_extra_whitespaces"))
            self.assertEqual(field_contents("tokenizer.ggml.bos_token_id"), 1)
            self.assertEqual(field_contents("tokenizer.ggml.eos_token_id"), 2)
            self.assertEqual(field_contents("tokenizer.ggml.unknown_token_id"), 0)
            self.assertTrue(field_contents("tokenizer.ggml.add_bos_token"))
            self.assertFalse(field_contents("tokenizer.ggml.add_eos_token"))

            tokens = field_contents("tokenizer.ggml.tokens")
            types = field_contents("tokenizer.ggml.token_type")
            scores = field_contents("tokenizer.ggml.scores")
            self.assertEqual(tokens[0], "<|unk|>")
            self.assertEqual(types[0], gguf.TokenType.CONTROL)
            self.assertEqual(tokens[3], "<0x00>")
            self.assertEqual(types[3], gguf.TokenType.BYTE)
            self.assertEqual(tokens[258], "<0xFF>")
            self.assertEqual(types[258], gguf.TokenType.BYTE)
            self.assertEqual(tokens[260], "\u2581hello")
            self.assertEqual(types[260], gguf.TokenType.NORMAL)
            self.assertEqual(scores[260], -2.0)
            self.assertEqual(sum(1 for t in types if t == gguf.TokenType.BYTE), 256)


if __name__ == "__main__":
    unittest.main()
