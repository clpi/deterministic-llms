"""Offline grading trust boundaries and phase semantics; no model calls."""
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
import importlib.metadata as metadata
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import analyze_idol_hf as A
import idol_prlm_verify as V


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def math_row(answer, *, run="m/math", status=None):
    return {"run_id": run, "question_id": "math:0", "benchmark": "math", "split": "reused",
            "index": 0, "model_key": "qwen0p6b", "method": "prlm_axes", "answer": answer,
            "text": "No boxed answer" if answer is None else "The result is \\boxed{" + answer + "}",
            "status": status or ("invalid" if answer is None else "ok"), "stop_reason": "max_new"}


class ScoringTests(unittest.TestCase):
    def test_each_prediction_goes_directly_to_its_own_gold_without_representative_clustering(self):
        # A non-transitive judge could cluster the wrong answer with the right
        # one. The only allowed comparisons here are each answer against gold.
        calls = []
        def parse(value, **_):
            return [value]
        def verify(gold, prediction, **_):
            calls.append((gold, prediction))
            return prediction == ["$2$"] or gold == ["$1$"]
        wrong = A.math_judgment(math_row("1"), {"gold": "2"}, parse, verify)
        right = A.math_judgment(math_row("2"), {"gold": "2"}, parse, verify)
        self.assertFalse(wrong["correct"])
        self.assertTrue(right["correct"])
        self.assertEqual(calls, [(["$2$"], ["$1$"]), (["$2$"], ["$2$"])])

    def test_parse_empty_parse_error_and_verify_error_are_false_with_reasons(self):
        def parse(value, **_):
            return [value]
        row = math_row("2")
        cases = [
            (lambda *a, **k: [], lambda *a, **k: True, "gold_parse_empty", None),
            (lambda value, **_: [] if value == "$2$" else [value], lambda *a, **k: True,
             "prediction_parse_empty", None),
        ]
        for parser, verifier, reason, error in cases:
            with self.subTest(reason=reason):
                result = A.math_judgment(row, {"gold": "3"}, parser, verifier)
                self.assertEqual((result["correct"], result["reason"], result["judge_error"]), (False, reason, error))
        def bad_parse(*_, **__):
            raise TimeoutError("bounded parse")
        def bad_verify(*_, **__):
            raise RuntimeError("bounded verify")
        self.assertEqual(A.math_judgment(row, {"gold": "2"}, bad_parse, bad_verify)["reason"], "gold_parse_error")
        result = A.math_judgment(row, {"gold": "2"}, parse, bad_verify)
        self.assertEqual((result["correct"], result["reason"], result["judge_error"]),
                         (False, "verification_error", "RuntimeError"))

    def test_missing_and_failed_predictions_remain_false_without_judge_calls(self):
        def unavailable(*_, **__):
            self.fail("missing answer reached symbolic verification")
        for status in ("invalid", "error"):
            result = A.math_judgment(math_row(None, status=status), {"gold": "2"}, unavailable, unavailable)
            self.assertFalse(result["correct"])
            self.assertEqual(result["reason"], "generation_error" if status == "error" else "missing_answer")

    def test_declared_answer_cannot_replace_original_last_boxed_output(self):
        row = math_row("1")
        row["text"] += " then \\boxed{2}"
        with self.assertRaisesRegex(ValueError, "declared answer differs"):
            A.math_judgment(row, {"gold": "1"}, lambda *a, **k: [1], lambda *a, **k: True)

    def test_versions_are_exact_pins(self):
        with patch.object(A.metadata, "version", side_effect=lambda name: A.MATH_PINS[name]):
            self.assertEqual(A.check_math_versions(), A.MATH_PINS)
        with patch.object(A.metadata, "version", return_value="0.9.0"):
            with self.assertRaisesRegex(ValueError, "math-verify==0.8.0"):
                A.check_math_versions()

    def test_actual_pinned_math_judge_and_full_denominator(self):
        try:
            A.check_math_versions()
        except (metadata.PackageNotFoundError, ValueError) as error:
            self.skipTest("optional pinned offline scorer: " + str(error))
        rows = [math_row("\\frac{1}{2}", run="correct"), math_row("\\frac{3}{2}", run="incorrect"),
                math_row(None, run="missing")]
        question = {"question_id": "math:0", "benchmark": "math", "index": 0,
                    "split": "reused", "problem": "one half", "gold": "0.5"}
        result = A.judgments(rows, [question])
        self.assertEqual(result["judgments"], {"correct": True, "incorrect": False, "missing": False})
        self.assertEqual(result["denominator"], 3)
        self.assertTrue(result["details"]["correct"]["truncated"])
        self.assertFalse(result["scorer"]["cross_prediction_clustering"])


class PhaseAndInputTests(unittest.TestCase):
    def test_worker_argument_is_bounded_and_forwarded_with_sequential_default(self):
        base = ["retained", "--outdir", "analysis", "--source-sha", "a" * 40,
                "--contract-sha256", "b" * 64, "--source-root", "producer"]
        def accepted(*args, **kwargs):
            return {"provenance": {"phase": "main", "execution": {"journal_workers": kwargs["workers"]}}}
        for options, workers in (([], 1), (["--workers", "4"], 4)):
            with self.subTest(workers=workers), patch.object(A, "analyze_bundle", side_effect=accepted) as analyze:
                output = io.StringIO()
                with redirect_stdout(output):
                    A.main(base + options)
                self.assertEqual(analyze.call_args.kwargs["workers"], workers)
                self.assertEqual(analyze.call_args.kwargs["source_root"], "producer")
                self.assertEqual(json.loads(output.getvalue())["journal_workers"], workers)
        for workers in (0, 5, True, 1.0):
            with self.subTest(invalid=workers), self.assertRaisesRegex(ValueError, "Journal workers"):
                A.analyze_bundle("missing-input", "unused-output", source_sha="a" * 40,
                                 contract_sha256="b" * 64, datasets={}, workers=workers)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            A.main(base + ["--workers", "5"])

    def test_smoke_never_calls_accuracy_or_policy_analysis(self):
        with patch.object(V, "analyze", side_effect=AssertionError("smoke accuracy forbidden")), \
             patch.object(V, "audit_policy", side_effect=AssertionError("smoke policy forbidden")), \
             patch.object(V, "analyze_policy", side_effect=AssertionError("smoke evaluation forbidden")):
            analysis, audit, evaluation = A.reports("smoke", [{"split": "smoke"}], [], {}, None, {})
        self.assertTrue(analysis["qualification_only"])
        self.assertIsNone(analysis["accuracy_estimates"])
        self.assertIsNone(analysis["paired_estimates"])
        self.assertNotIn("groups", analysis)
        self.assertFalse(audit["applicable"])
        self.assertFalse(evaluation["applicable"])
        with self.assertRaises(ValueError):
            A.reports("smoke", [{"split": "eval"}], [], {}, None, {})
        with self.assertRaises(ValueError):
            A.reports("smoke", [{"split": "smoke"}], [], {}, {}, {})

    def test_main_cannot_shrink_population_or_drop_a_declared_model(self):
        contract = json.loads((A.HARNESS.parent / "tasks/IDOL_HF_E2E_CONTRACT.json").read_text())
        run = {"schema": "prlm.idol-hf.run.v1", "phase": "main", "completed": True,
               "controls_completed": True, "expected_runs": 1280, "completed_runs": 1280}
        self.assertEqual(len(A.population(contract, run)), 160)
        changed = deepcopy(contract)
        changed["models"].pop("qwen1p7b")
        with self.assertRaisesRegex(ValueError, "inventory"):
            A.population(changed, run)
        changed = deepcopy(contract)
        changed["questions"]["gsm8k"]["eval"].pop()
        with self.assertRaisesRegex(ValueError, "96 EVAL"):
            A.population(changed, run)
        changed = deepcopy(contract)
        changed["questions"]["gsm8k"]["eval"][0] = changed["questions"]["gsm8k"]["dev"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            A.population(changed, run)
        with self.assertRaisesRegex(ValueError, "completion counters"):
            A.population(contract, {**run, "completed_runs": 1279})

    def test_gold_and_problem_are_checked_against_actual_pinned_dataset_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "math.jsonl"
            path.write_text('{"problem":"one half","answer":"0.5"}\n')
            digest = A.file_hash(path)
            contract = {"datasets": {"math": {"repo": "example/math", "revision": "a" * 40,
                "file": "test.jsonl", "population": 1, "sha256": digest}}}
            question = {"question_id": "math:0", "benchmark": "math", "index": 0,
                        "problem": "one half", "gold": "0.5", "dataset_sha256": digest}
            inputs = A.validate_datasets([question], contract, {"math": path})
            self.assertEqual(inputs["math"]["sha256"], digest)
            for field in ("gold", "problem"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "problem or gold"):
                    A.validate_datasets([{**question, field: "forged"}], contract, {"math": path})
            path.write_text('{"problem":"one half","answer":"forged"}\n')
            with self.assertRaisesRegex(ValueError, "dataset bytes"):
                A.validate_datasets([question], contract, {"math": path})

    def test_source_and_contract_must_match_explicit_external_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract = {"schema": "test"}
            for name in ("launcher/CONTRACT.json", "experiment/CONTRACT.json"):
                write(root / name, contract)
            digest = A.file_hash(root / "experiment/CONTRACT.json")
            source = {"schema": "prlm.idol-hf.source.v1", "source_sha": "a" * 40,
                      "contract_sha256": digest,
                      "files": {"tasks/IDOL_HF_E2E_CONTRACT.json": {"sha256": digest}}}
            write(root / "launcher/SOURCE.json", source)
            write(root / "experiment/RUN.json", {"contract_sha256": digest})
            self.assertEqual(A.validate_source(root, digest, "a" * 40), source)
            with self.assertRaisesRegex(ValueError, "immutable pins"):
                A.validate_source(root, digest, "b" * 40)
            write(root / "experiment/CONTRACT.json", {"schema": "forged"})
            with self.assertRaisesRegex(ValueError, "contract bytes"):
                A.validate_source(root, digest, "a" * 40)

    def test_model_receipts_bind_weights_runtime_and_original_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract = {"models": {key: {"repo": key, "revision": "a" * 40,
                        "weights_sha256": {"model.safetensors": "b" * 64}} for key in A.MODEL_KEYS},
                "runtime": {"dtype": "float32", "attention": "sdpa", "tf32": False,
                            "dependencies": {"wasmtime": "51.0.0"}},
                "native": {"source_sha256": "c" * 64, "artifact_sha256": "d" * 64,
                           "build_record_sha256": "e" * 64}}
            source = {"files": {"harness/idol_inference.py": {"sha256": "f" * 64}}}
            for key, spec in contract["models"].items():
                write(root / "models" / (key + ".json"), {"repo": key, "revision": spec["revision"],
                    "files_sha256": spec["weights_sha256"], "dtype": "float32", "attention": "sdpa", "tf32": False,
                    "adapter_sha256": "f" * 64, "native": {"source_sha256": "c" * 64,
                    "wasm_sha256": "d" * 64, "build_record_sha256": "e" * 64, "engine_version": "51.0.0"}})
            self.assertEqual(set(A.validate_models(root, contract, source)), A.MODEL_KEYS)
            path = root / "models/qwen0p6b.json"
            original = json.loads(path.read_text())
            for change in ({"revision": "wrong"}, {"tf32": 0}, {"adapter_sha256": "0" * 64},
                           {"files_sha256": {"model.safetensors": "0" * 64}}):
                write(path, {**original, **change})
                with self.subTest(change=change), self.assertRaises(ValueError):
                    A.validate_models(root, contract, source)

    def test_output_manifest_binds_every_file_is_reproducible_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = {name: {"schema": "fixture", "qualification_only": True} for name in A.OUTPUTS}
            manifest = A.write_outputs(root / "first", outputs, {"phase": "smoke"})
            A.write_outputs(root / "second", outputs, {"phase": "smoke"})
            for name in (*A.OUTPUTS, "MANIFEST.json"):
                self.assertEqual((root / "first" / name).read_bytes(), (root / "second" / name).read_bytes())
            self.assertEqual(manifest["outputs"], {name: A.file_identity(root / "first" / name) for name in A.OUTPUTS})
            with self.assertRaisesRegex(ValueError, "fresh analysis"):
                A.write_outputs(root / "first", outputs, {})

    def test_input_manifest_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "record.json").write_text("{}")
            (root / "linked.json").symlink_to(root / "record.json")
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                A.tree_identity(root)


if __name__ == "__main__":
    unittest.main()
