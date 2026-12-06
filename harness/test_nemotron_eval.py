"""Synthetic, CPU-only boundary tests; no model download, API, or paid job."""
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import nemotron_eval as N
import nemotron_run as B
import selective_policy as S


DATA = [{"unique_id": f"fixture-{i}", "problem": f"Synthetic arithmetic question {i}: calculate 6*7.",
         "answer": "42", "solution": "private reference solution"} for i in range(500)]
QUESTIONS = [{"index": i, "unique_id": r["unique_id"], "problem": r["problem"]} for i, r in enumerate(DATA)]


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, enable_thinking, add_generation_prompt):
        assert enable_thinking is True and add_generation_prompt is True
        return [1, 2, 3] if tokenize else "\n".join(m["content"] for m in messages) + "\n<think>\n"


class Engine:
    def __init__(self, **kwargs):
        self.kwargs, self.calls, self.mutate, self.failure = kwargs, [], None, None

    def generate(self, prompts, sampling_params, use_tqdm):
        self.calls.append((prompts, sampling_params))
        if self.failure:
            raise self.failure
        outputs = [SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], request_id=str(i), finished=True,
                    outputs=[SimpleNamespace(text="reasoning</think>\n\\boxed{42}", token_ids=[4, 2, 9],
                                             finish_reason="stop", stop_reason=2)],
                    metrics=SimpleNamespace(arrival_time=1.0, first_scheduled_time=1.1,
                                            first_token_time=1.2, finished_time=2.0))
                   for i, p in enumerate(prompts)]
        if self.mutate:
            self.mutate(outputs)
        return outputs


def backend(c=None):
    return N.VLLMBackend("/synthetic-model", Tokenizer(), c or N.contract(), Engine,
                         lambda **kwargs: SimpleNamespace(**kwargs))


def setup_receipts(directory, c, phase, questions=QUESTIONS, scope=None):
    directory = Path(directory)
    source = {"repo": "clpi/deterministic-llms", "source_sha": "1" * 40,
              "files": {name: N.file_hash(N.ROOT / name) for name in N.SOURCE_FILES}}
    runtime = {"packages": {"vllm": "0.15.1"}, "declared_image": c["image"]["reference"]}
    model_files = {"synthetic.safetensors": {"bytes": 1, "sha256": "2" * 64}}
    if scope is None:
        scope = {"kind": "math500", "dataset": c["dataset"], "phase": phase,
                 "ordered_question_sha256": N.digest(questions), "records": len(questions),
                 "benchmark_scoring_allowed": True}
    provenance = {"run_id": f"synthetic-fixture-only-{phase}", "source": source, "model": c["model"], "scope": scope,
                  "effective_contract_sha256": c["effective_sha256"], "runtime_sha256": N.digest(runtime),
                  "model_files_sha256": N.digest(model_files), "model_loading_wall_seconds": 0.0}
    for name, value in (("SOURCE.json", source), ("RUNTIME.json", runtime), ("MODEL_FILES.json", model_files),
                        ("PROVENANCE.json", provenance), ("EFFECTIVE_CONTRACT.json", c)):
        N.atomic_json(directory / name, value)
    return provenance


class NemotronTests(unittest.TestCase):
    def setUp(self):
        self.c = N.contract()

    def execute(self, directory, phase="smoke", model=None, deadline=None):
        provenance = setup_receipts(directory, self.c, phase)
        with contextlib.redirect_stdout(io.StringIO()):
            return N.execute_phase(model or backend(self.c), N.specifications(QUESTIONS, phase), self.c,
                                   phase, directory, provenance, deadline)

    def validate(self, directory):
        with patch.object(N, "dataset_bytes", return_value=DATA):
            return N.validate_run(directory, "synthetic-fixture-only")

    def test_frozen_contract_runtime_and_bootstrap_file_inventory(self):
        self.assertEqual(self.c["generation"]["max_num_seqs"], 32)
        self.assertEqual(self.c["generation"]["batch_size"], 32)
        self.assertEqual(self.c["generation"]["max_new_tokens"], 8192)
        amendment = json.loads((N.ROOT / "tasks/NEMOTRON_MATH_RUNTIME_AMENDMENT.json").read_text())
        memory = amendment["architecture_memory_estimate"]
        self.assertEqual(memory["persistent_kv_plus_ssm_bytes_for_32_sequences"],
                         32 * (memory["kv_bytes_per_sequence_at_16384_tokens"] + memory["ssm_bytes_per_sequence"]))
        self.assertEqual(B.FILES, N.SOURCE_FILES)

    def test_exact_phase_and_sampling_inventory(self):
        smoke = N.specifications(QUESTIONS, "smoke")
        primary, secondary = N.specifications(QUESTIONS, "primary"), N.specifications(QUESTIONS, "secondary")
        self.assertEqual(len(smoke), 8)
        self.assertEqual([s["index"] for s in primary], list(range(500)))
        self.assertEqual([s["index"] for s in secondary], list(range(0, 500, 5)))
        self.assertEqual(N.sampling(smoke[-1], self.c)["temperature"], 1.0)
        self.assertEqual(N.sampling(smoke[-1], self.c)["top_p"], .95)
        self.assertEqual(smoke[-1]["seed"], 1729 + 383)

    def test_generation_input_projection_and_label_rejection(self):
        with patch.object(N, "dataset_bytes", return_value=DATA):
            questions = N.load_questions("not-read", self.c)
        self.assertEqual(questions, QUESTIONS)
        for field in ("answer", "gold", "solution", "difficulty", "future_cost"):
            spec = dict(N.specifications(questions, "smoke")[0], **{field: "forbidden"})
            with self.assertRaises(ValueError):
                N.make_batch_action(backend(), [spec], self.c, "test")

    def test_final_segment_nested_box_and_truncation_extraction(self):
        self.assertIsNone(N.final_answer("reasoning \\boxed{42}"))
        self.assertIsNone(N.final_answer("\\boxed{42}</think>still no final box"))
        self.assertEqual(N.final_answer("r</think>\\boxed{1} later \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        self.assertEqual(N.final_answer("r</think>\\boxed{\\{1,2\\}}"), "\\{1,2\\}")
        self.assertEqual(N.final_answer("r</think>\\boxed{42} later incomplete \\boxed{"), "42")
        self.assertIsNone(N.final_answer("r</think>\\boxed{}"))

    def test_vllm_uses_native_bounded_offline_configuration(self):
        model = backend()
        kwargs = model.llm.kwargs
        self.assertEqual(kwargs["max_num_seqs"], 32)
        self.assertEqual(kwargs["mamba_ssm_cache_dtype"], "float32")
        self.assertFalse(kwargs["enable_prefix_caching"])
        rows = model.generate(N.specifications(QUESTIONS, "smoke")[:2])
        self.assertEqual(rows[0]["answer"], "42")
        self.assertEqual(rows[0]["request_latency_seconds"], 1.0)
        self.assertEqual(rows[0]["generated_tokens"], 3)

    def test_prompt_alignment_missing_output_and_token_overrun_rejected(self):
        spec = N.specifications(QUESTIONS, "smoke")[:1]
        mutations = [lambda out: out.clear(),
                     lambda out: setattr(out[0], "prompt_token_ids", [99]),
                     lambda out: setattr(out[0], "finished", False),
                     lambda out: setattr(out[0].outputs[0], "token_ids", list(range(8193))),
                     lambda out: setattr(out[0].outputs[0], "finish_reason", "abort")]
        for mutate in mutations:
            model = backend()
            model.llm.mutate = mutate
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                model.generate(spec)
        model = backend()
        model.tokenizer.apply_chat_template = lambda *a, tokenize, **kw: list(range(8193)) if tokenize else "prompt"
        with self.assertRaises(ValueError):
            model.generate(spec)
        self.assertFalse(model.llm.calls)

    def test_lazy_single_action_and_shared_scheduler_receipts(self):
        loaded = []
        def loader(c, directory):
            loaded.append(directory)
            return backend(c), {"runtime_sha256": "3" * 64, "model_files_sha256": "4" * 64}
        with tempfile.TemporaryDirectory() as temp:
            lazy = N.LazyVLLMBackend(receipt_directory=temp, loader=loader)
            action = N.make_answer_action(lazy, {"id": "new", "problem": "6*7?"}, 0, "strong")
            self.assertEqual(action.worst_case_cost, 8192)
            self.assertFalse(loaded)
            blocked = S.decide([action], S.Policy("blocked", 8191, max_actions=1, min_votes=1, min_share="1"))
            self.assertFalse(loaded)
            self.assertEqual(blocked.consumed_cost, 0)
            # Invoke through the shared scheduler to check subclass compatibility.
            decision = S.decide([action], S.Policy("admitted", 8192, max_actions=1, min_votes=1, min_share="1"))
            self.assertEqual(decision.answer, "42")
            self.assertEqual(decision.consumed_cost, 3)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(len(lazy.observations), 1)
            self.assertTrue((Path(temp) / "call-000000.json").exists())
            observed = N.make_answer_action(lazy, {"id": "second", "problem": "6*7?"}, 1, "strong2").execute()
            self.assertIsInstance(observed, S.Observation)
            self.assertEqual(observed.prompt_tokens, 3)
            self.assertEqual(len(loaded), 1)

    def test_output_overrun_propagates_through_shared_scheduler(self):
        model = backend(N.custom_configuration())
        model.llm.mutate = lambda out: setattr(out[0].outputs[0], "token_ids", [7] * 8193)
        action = N.make_answer_action(model, {"id": "new", "problem": "6*7?"}, 0, "strong")
        with self.assertRaises(S.ContractViolation):
            S.decide([action], S.Policy("bounded", 8192, max_actions=1, min_votes=1, min_share="1"))

    def test_replayed_row_overrun_is_not_masked_by_a_wrong_reported_count(self):
        c = N.custom_configuration()
        model = backend(c)
        normal = model.generate
        def malformed(specs):
            rows = normal(specs)
            rows[0]["output_token_ids"] = [7] * 8193
            rows[0]["generated_tokens"] = 1
            return rows
        model.generate = malformed
        action = N.make_answer_action(model, {"id": "new", "problem": "6*7?"}, 0, "strong")
        with self.assertRaises(S.ContractViolation):
            S.decide([action], S.Policy("bounded", 8192, max_actions=1, min_votes=1, min_share="1"))

    def test_worker_overrun_retains_an_uncertified_failure_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            model = backend()
            model.llm.mutate = lambda out: setattr(out[0].outputs[0], "token_ids", [7] * 8193)
            with self.assertRaises(S.ContractViolation):
                self.execute(temp, model=model)
            run = json.loads((Path(temp) / "RUN.json").read_text())
            self.assertFalse(run["complete"])
            self.assertFalse(run["cost_cap_certified"])
            self.assertTrue(run["unresolved_actual_consumption"])
            self.assertIsNone(run["batches"][-1]["charged_generated_tokens"])
            self.assertEqual(run["batches"][-1]["status"], "CONTRACT_VIOLATION")

    def test_reservation_persisted_before_execution_actual_tokens_refunded(self):
        with tempfile.TemporaryDirectory() as temp:
            model = backend()
            original = model.generate
            reservations = []
            def generate(specs):
                recorded = json.loads((Path(temp) / "RUN.json").read_text())
                self.assertEqual(recorded["batches"][-1]["status"], "RESERVED")
                reservations.append(recorded["generation_token_charge"])
                return original(specs)
            model.generate = generate
            run = self.execute(temp, model=model)
            self.assertTrue(run["complete"])
            self.assertEqual(reservations, [32768, 32768 + 12])
            self.assertEqual(run["generation_token_charge"], 24)
            self.assertEqual(run["total_returned_processed_tokens"], 48)
            self.assertEqual(len(self.validate(temp)[4]), 8)

    def test_failure_charges_whole_reservation_and_partial_stays_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            model = backend()
            model.llm.failure = RuntimeError("synthetic failure")
            run = self.execute(temp, model=model)
            self.assertFalse(run["complete"])
            self.assertEqual(run["status"], "BATCH_FAILED")
            self.assertEqual(run["generation_token_charge"], 32768)
            self.assertEqual(len(self.validate(temp)[4]), 0)
        with tempfile.TemporaryDirectory() as temp:
            run = self.execute(temp, deadline=-1)
            self.assertEqual(run["status"], "TIME_LIMIT_BETWEEN_BATCHES")
            self.assertEqual(run["generation_token_charge"], 0)
            self.assertFalse(self.validate(temp)[1]["complete"])

    def test_exact_full500_synthetic_end_to_end_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            run = self.execute(temp, phase="primary")
            self.assertEqual(len(run["batches"]), 16)
            self.assertEqual(run["actual_returned_generated_tokens"], 1500)
            self.assertEqual(len(self.validate(temp)[4]), 500)

    def test_rehashed_regime_prompt_and_ledger_tampering_rejected(self):
        mutations = [lambda r: r.update(seed=4),
                     lambda r: r["sampling"].update(temperature=.7),
                     lambda r: r.update(prompt="changed", prompt_sha256=N.hashlib.sha256(b"changed").hexdigest()),
                     lambda r: r.update(truncated=True),
                     lambda r: r.update(request_latency_seconds=99),
                     lambda r: r.update(protocol="other")]
        for mutate in mutations:
            with self.subTest(mutation=mutate), tempfile.TemporaryDirectory() as temp:
                self.execute(temp)
                path = Path(temp) / "nemotron.jsonl"
                with path.open() as stream:
                    rows = [json.loads(line) for line in stream]
                mutate(rows[0])
                rows[0]["sha256"] = N.digest({k: v for k, v in rows[0].items() if k != "sha256"})
                N.write_batch(path, rows)
                run = json.loads((Path(temp) / "RUN.json").read_text())
                run["row_files"]["nemotron.jsonl"] = N.file_hash(path)
                N.atomic_json(Path(temp) / "RUN.json", run)
                with self.assertRaises(ValueError):
                    self.validate(temp)
        with tempfile.TemporaryDirectory() as temp:
            run = self.execute(temp)
            run["generation_token_charge"] = 0
            N.atomic_json(Path(temp) / "RUN.json", run)
            with self.assertRaises(ValueError):
                self.validate(temp)

    def test_missing_extra_or_mixed_source_receipts_rejected(self):
        for field in ("run_id", "scope", "model", "source"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                self.execute(temp)
                provenance = json.loads((Path(temp) / "PROVENANCE.json").read_text())
                provenance[field] = "corrupted"
                N.atomic_json(Path(temp) / "PROVENANCE.json", provenance)
                with self.assertRaises(ValueError):
                    self.validate(temp)
        with tempfile.TemporaryDirectory() as temp:
            self.execute(temp)
            (Path(temp) / "nemotron.jsonl").unlink()
            with self.assertRaises(ValueError):
                self.validate(temp)

    def test_custom_input_scope_is_hash_bound_and_cannot_be_benchmark_scored(self):
        c = N.custom_configuration()
        with tempfile.TemporaryDirectory() as temp:
            input_path = Path(temp) / "INPUT.txt"
            input_path.write_text(json.dumps({"id": "mine", "problem": "6*7?"}) + "\n")
            questions, scope = N.load_custom_questions(input_path, c)
            scope["regime"] = "greedy"
            provenance = setup_receipts(temp, c, "custom", questions, scope)
            specs = [{**q, "regime": "greedy", "seed": 1729 + q["index"]} for q in questions]
            with contextlib.redirect_stdout(io.StringIO()):
                N.execute_phase(backend(c), specs, c, "custom", temp, provenance)
            self.assertTrue(N.validate_run(temp)[1]["complete"])
            with self.assertRaisesRegex(ValueError, "custom input cannot"):
                N.grade(temp, "unused")
            input_path.write_text(json.dumps({"id": "mine", "problem": "changed"}) + "\n")
            with self.assertRaises(ValueError):
                N.validate_run(temp)

    def test_custom_input_rejects_gold_duplicates_and_wrong_shape(self):
        c = N.custom_configuration()
        cases = [[{"id": "x", "problem": "q", "answer": "gold"}],
                 [{"id": "x", "problem": "q"}, {"id": "x", "problem": "r"}],
                 [{"id": 1, "problem": "q"}], [{"id": "x", "problem": ""}], []]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.jsonl"
            for rows in cases:
                path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    N.load_custom_questions(path, c)

    def test_paired_grading_requires_exact_complete_separate_cohorts(self):
        judge = SimpleNamespace(parse=lambda text: [text], verify=lambda a, b, **kwargs: a == b)
        with tempfile.TemporaryDirectory() as primary, tempfile.TemporaryDirectory() as secondary:
            self.execute(primary, "primary")
            self.execute(secondary, "secondary")
            with patch.object(N, "dataset_bytes", return_value=DATA), patch.dict(sys.modules, {"math_verify": judge}), \
                    patch.object(N.importlib.metadata, "version", return_value="0.8.0"):
                paired = N.paired_grade(primary, secondary, "synthetic-only")
                self.assertEqual(paired["n"], 100)
                self.assertEqual(paired["both_correct"], 100)
                self.assertIsNone(paired["policy_selection"])
                self.assertEqual(paired["ids"], list(range(0, 500, 5)))
                run = json.loads((Path(secondary) / "RUN.json").read_text())
                run.update(complete=False, status="TIME_LIMIT_BETWEEN_BATCHES")
                N.atomic_json(Path(secondary) / "RUN.json", run)
                with self.assertRaisesRegex(ValueError, "complete primary 500"):
                    N.paired_grade(primary, secondary, "synthetic-only")

    def test_source_bootstrap_is_pinned_and_records_exact_downloaded_bytes(self):
        responses = {name: (N.ROOT / name).read_bytes() for name in B.FILES}
        calls = []
        def open_url(url, timeout):
            calls.append(url)
            name = url.split("/" + "a" * 40 + "/", 1)[1]
            return io.BytesIO(responses[name])
        with tempfile.TemporaryDirectory() as temp, patch.object(B.urllib.request, "urlopen", side_effect=open_url):
            manifest = B.fetch_source("a" * 40, temp)
            self.assertEqual(len(calls), len(B.FILES))
            with patch.object(N, "ROOT", Path(temp)):
                self.assertEqual(N.source_receipt("a" * 40)["files"], manifest["files"])
                (Path(temp) / B.FILES[0]).write_text("modified source")
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    N.source_receipt("a" * 40)
            with self.assertRaises(ValueError):
                B.fetch_source("main", temp)

    def test_real_checkpoint_transport_roundtrip_preserves_full500_and_receipts(self):
        import hf_checkpoint_stream as H
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "original"
            original.mkdir()
            provenance = setup_receipts(original, self.c, "primary")
            job = {"source_sha": "1" * 40, "attempt_id": "synthetic-transport",
                   "run_id": provenance["run_id"], "scope_complete": False,
                   "retained_manifest_sha256": None}
            N.atomic_json(original / "JOB_RECEIPT.json", job)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                run = N.execute_phase(backend(self.c), N.specifications(QUESTIONS, "primary"), self.c,
                        "primary", original, provenance,
                        checkpoint=lambda path, start: H.emit_checkpoint(path, start, pace_seconds=0))
                job.update(scope_complete=run["complete"], status=run["status"])
                N.atomic_json(original / "JOB_RECEIPT.json", job)
                H.emit_terminal(original)
            H.ingest(io.StringIO(log.getvalue()), root / "frames")
            result = H.assemble(root / "frames", root / "assembled")
            self.assertTrue(result["terminal"])
            self.assertEqual((original / "nemotron.jsonl").read_bytes(),
                             (root / "assembled/nemotron.jsonl").read_bytes())
            self.assertEqual(len(self.validate(root / "assembled")[4]), 500)
            final_job = json.loads((root / "assembled/JOB_RECEIPT.json").read_text())
            final_job["source_sha"] = "5" * 40
            N.atomic_json(root / "assembled/JOB_RECEIPT.json", final_job)
            with self.assertRaises(ValueError):
                self.validate(root / "assembled")

    def test_complete_custom_run_streams_consistent_final_metadata(self):
        import hf_checkpoint_stream as H
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            input_path = root / "questions.jsonl"
            input_path.write_text(json.dumps({"id": "mine", "problem": "6*7?"}) + "\n")
            source = {"repo": "clpi/deterministic-llms", "source_sha": "1" * 40,
                      "files": {name: N.file_hash(N.ROOT / name) for name in N.SOURCE_FILES}}
            def loader(c, directory):
                runtime = {"packages": {"vllm": "0.15.1"}, "declared_image": c["image"]["reference"]}
                model_files = {"synthetic.safetensors": {"bytes": 1, "sha256": "2" * 64}}
                N.atomic_json(Path(directory) / "RUNTIME.json", runtime)
                N.atomic_json(Path(directory) / "MODEL_FILES.json", model_files)
                return backend(c), {"runtime_sha256": N.digest(runtime), "model_files_sha256": N.digest(model_files),
                                    "model_loading_wall_seconds": 0.0}
            args = SimpleNamespace(phase="custom", outdir=str(root / "worker"), source_sha="1" * 40,
                    input_jsonl=str(input_path), dataset=None, regime="greedy", require_mounted_output=False,
                    seconds=20, attempt_id="synthetic-worker", export_mode="checkpoints")
            checkpoint = H.emit_checkpoint
            log = io.StringIO()
            with patch.object(N, "source_receipt", return_value=source), patch.object(N, "load_backend", side_effect=loader), \
                    patch.object(N.signal, "signal"), patch.object(H, "emit_checkpoint", side_effect=lambda p, s: checkpoint(p, s, pace_seconds=0)), \
                    contextlib.redirect_stdout(log):
                self.assertEqual(N.run(args), 0)
            H.ingest(io.StringIO(log.getvalue()), root / "frames")
            H.assemble(root / "frames", root / "assembled")
            self.assertTrue(N.validate_run(root / "assembled")[1]["complete"])
            retained = json.loads((root / "assembled/ARTIFACT_FILES.json").read_text())
            self.assertTrue(all(N.file_hash(root / "assembled" / name) == sha for name, sha in retained.items()))


if __name__ == "__main__":
    unittest.main()
