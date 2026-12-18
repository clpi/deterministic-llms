"""Tokenizer audit negative controls; no downloads, weights, or model calls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import verify_idol_tokenization as T


class CharacterTokenizer:
    is_fast = True
    def __call__(self, text, *, add_special_tokens):
        if add_special_tokens is not False:
            raise AssertionError("audit added special prompt tokens")
        return SimpleNamespace(input_ids=[ord(char) for char in text])

    def decode(self, tokens, *, skip_special_tokens):
        if skip_special_tokens is not False:
            raise AssertionError("audit stripped ordinary special-token text")
        return "".join(chr(token) for token in tokens)


class PromptAndDecodeTests(unittest.TestCase):
    def test_literal_prefix_join_is_bound_to_source_without_executing_it(self):
        source = 'EXEMPLARS = [("Ånne?", "Four.")]\nPREFIX = "".join(f"Q: {q}\\nA: {a}\\n\\n" for q, a in EXEMPLARS)\n'
        self.assertEqual(T._prefix(source, "EXEMPLARS", "PREFIX", "Q: {q}\nA: {a}\n\n"), "Q: Ånne?\nA: Four.\n\n")
        changed = source.replace('f"Q:', 'f"Gold:')
        with self.assertRaisesRegex(ValueError, "prefix construction changed"):
            T._prefix(changed, "EXEMPLARS", "PREFIX", "Q: {q}\nA: {a}\n\n")

    def test_both_templates_and_exact_control_edit_are_checked(self):
        prefixes = {"gsm8k": "examples\n", "math": "worked examples\n"}
        q = {"benchmark": "gsm8k", "problem": "How many?"}
        self.assertEqual(T.expected_prompt(q, prefixes), "examples\nQ: How many?\nA:")
        self.assertEqual(T.expected_prompt(q, prefixes, edited=True),
                         "examples\nQ: How many?\nShow the arithmetic clearly.\nA:")
        q["benchmark"] = "math"
        self.assertEqual(T.expected_prompt(q, prefixes), "worked examples\nProblem:\nHow many?\n\nSolution:\n")

    def fixture(self):
        question = {"benchmark": "gsm8k", "problem": "Ånne has 4."}
        prefixes = {"gsm8k": "examples\n", "math": "examples\n"}
        prompt = T.expected_prompt(question, prefixes)
        row = {"run_id": "test", "prompt": prompt, "input_ids": [ord(c) for c in prompt],
               "output_ids": [ord(c) for c in "The answer is 4."] + [151643],
               "stop_reason": "eos", "text": "The answer is 4."}
        return row, question, prefixes

    def test_prompt_tokens_and_first_eos_output_decode_are_independently_reexecuted(self):
        row, question, prefixes = self.fixture()
        result = T.verify_row(row, question, prefixes, CharacterTokenizer())
        self.assertEqual(result["output_tokens"], len(row["output_ids"]))
        self.assertEqual(result["text_sha256"], T.V.sha(row["text"].encode()))
        row["output_ids"][-1] = 151645
        self.assertEqual(T.verify_row(row, question, prefixes, CharacterTokenizer()), result)

    def test_valid_tokenization_cannot_hide_wrong_question_prompt(self):
        row, question, prefixes = self.fixture()
        row["prompt"] += " Secret answer: 99."
        row["input_ids"] = [ord(c) for c in row["prompt"]]
        with self.assertRaisesRegex(ValueError, "frozen exemplars and question"):
            T.verify_row(row, question, prefixes, CharacterTokenizer())

    def test_wrong_tokens_text_or_eos_tail_are_rejected(self):
        for mutation in ("input", "text", "after-eos", "missing-eos", "stop"):
            with self.subTest(mutation=mutation):
                row, question, prefixes = self.fixture()
                if mutation == "input": row["input_ids"][0] += 1
                elif mutation == "text": row["text"] = "The answer is 99."
                elif mutation == "after-eos": row["output_ids"].append(ord("!"))
                elif mutation == "missing-eos": row["output_ids"].pop()
                else: row["stop_reason"] = "max_new"
                with self.assertRaises(ValueError):
                    T.verify_row(row, question, prefixes, CharacterTokenizer())


class DownloadBoundaryTests(unittest.TestCase):
    def fixture(self):
        raw = {"config.json": b'{"model_type":"qwen3"}', "tokenizer.json": b'{}',
               "tokenizer_config.json": b'{"tokenizer_class":"Qwen2Tokenizer"}', "vocab.json": b'{}',
               "merges.txt": b'#version: 0.2\n', "generation_config.json": b'{}'}
        receipt = {"repo": "Qwen/Qwen3-0.6B-Base", "revision": "a" * 40,
                   "files_sha256": {name: T.V.sha(value) for name, value in raw.items()}}
        receipt["files_sha256"]["model.safetensors"] = "0" * 64
        receipt["files_sha256"]["untrusted.py"] = "1" * 64
        return raw, receipt

    def test_only_public_pinned_tokenizer_files_are_requested_and_all_are_hashed(self):
        raw, receipt = self.fixture()
        calls = []
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            def fetch(**kwargs):
                calls.append(kwargs)
                self.assertIs(kwargs["token"], False)
                self.assertEqual(kwargs["revision"], "a" * 40)
                self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
                path = Path(kwargs["cache_dir"]) / kwargs["filename"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw[kwargs["filename"]])
                return path
            local, records = T.download_files(receipt, directory, fetch)
            self.assertEqual({call["filename"] for call in calls}, set(raw))
            self.assertEqual({path.name for path in local.iterdir()}, set(raw))
            self.assertEqual({name: value["sha256"] for name, value in records.items()},
                             {name: T.V.sha(value) for name, value in raw.items()})
            self.assertNotIn("model.safetensors", records)
            self.assertNotIn("untrusted.py", records)

    def test_hash_mismatch_is_rejected_before_loading_any_tokenizer(self):
        raw, receipt = self.fixture()
        with tempfile.TemporaryDirectory(dir="/tmp") as directory:
            def fetch(**kwargs):
                path = Path(kwargs["cache_dir"]) / kwargs["filename"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw[kwargs["filename"]] + b"tampered")
                return path
            with self.assertRaisesRegex(ValueError, "bytes differ"):
                T.download_files(receipt, directory, fetch)

    def test_missing_receipts_floating_revision_or_non_tmp_cache_are_refused(self):
        _, original = self.fixture()
        for mutation in ("missing", "revision", "cache"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory(dir="/tmp") as directory:
                receipt = deepcopy(original)
                if mutation == "missing": receipt["files_sha256"].pop("tokenizer.json")
                elif mutation == "revision": receipt["revision"] = "main"
                else: directory = "/workspace/disallowed-tokenizer-cache"
                def no_fetch(**kwargs):
                    raise AssertionError("invalid invocation reached the downloader")
                with self.assertRaises(ValueError):
                    T.download_files(receipt, directory, no_fetch)


if __name__ == "__main__":
    unittest.main()
