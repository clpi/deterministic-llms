"""CPU-only protocol controls; fake generations are never empirical evidence."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import executable_relations as E
import executable_relations_benchmark as B
import executable_relations_hf as H
import executable_work as W
import executable_work_provider as P
import guided_json as G
import incremental_runtime as R


class Tokenizer:
    def __init__(self):
        self.template = "fixture-chat-v1"

    def get_chat_template(self):
        return self.template

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return "<user>" + messages[0]["content"] + "</user><assistant>"


class Model:
    """Explicit protocol fixture shaped like idol_inference.Model."""
    def __init__(self, answer='{"result":[]}', failure=False):
        self.tok = Tokenizer()
        self.inputs = {"repo": "fixture/no-neural-model", "revision": "test", "max_context_tokens": 100000,
                       "native": {"kind": "fixture-not-compiled-execution"}, "eos_ids": [0]}
        self.forward_calls, self.generated_tokens = 0, 0
        self.answer, self.failure, self.calls = answer, failure, []
        self.constraints = None

    def encode(self, text):
        return [ord(char) for char in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens if token != 0)

    def generate(self, requests, output, *, deadline, constraints=None):
        self.calls.append(deepcopy(requests))
        self.constraints = None if constraints is None else list(constraints)
        assert len(requests) == 1 and time.monotonic() < deadline
        request = requests[0]
        assert request["input_ids"] == self.encode(request["prompt"])
        output = Path(output)
        (output / "traces").mkdir(exist_ok=True)
        (output / "audits").mkdir(exist_ok=True)
        stem = hashlib.sha256(request["run_id"].encode()).hexdigest()
        path = output / "traces" / (stem + ".jsonl")
        ids = (self.encode(self.answer) + [0])[:request["invocation"]["max_new"]]
        traces = []
        for index, token in enumerate(ids):
            trace = {"step": index, "prefix_sha256": "fixture", "base_sha256": "fixture",
                     "weights": [0, 0], "oracle_equal": True,
                     "selection": {"token": token, "visited": 257}}
            if index == 0:
                rel = "audits/" + stem + "-0000.i32.gz"
                (output / rel).write_bytes(gzip.compress(b"fixture scores", mtime=0))
                trace["raw_base_path"] = rel
            traces.append(trace)
            self.forward_calls += 1
            self.generated_tokens += 1
            if self.failure:
                path.write_text(R.canonical(trace) + "\n")
                raise TimeoutError("fixture interrupted after an actual fixture token")
        path.write_text("".join(R.canonical(trace) + "\n" for trace in traces))
        return [{"output_ids": ids, "text": self.decode(ids), "stop_reason": "eos" if ids[-1] == 0 else "max_new",
                 "native": {"steps": len(ids), "mismatches": 0, "audit_steps": [0],
                            "trace_path": str(path.relative_to(output)), "trace_sha256": H.file_hash(path)},
                 "metrics": {"generation_seconds": .01, "batch_size": 1,
                             "model_forward_passes": len(ids), "native_seconds": .001}}]


class NativeWorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="native-work-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.events = []

    def adapter(self, answer='{"result":[]}', failure=False):
        model = Model(answer, failure)
        return model, H.NativeLM(model, self.root, time.monotonic() + 60, self.events.append)

    def public_request(self):
        return {"schema": W.SCHEMA, "intent": "Return all rows unchanged.",
                "inputs": {"rows": {"present": True, "value": []}}, "outputs": ["result"],
                "output_format": "Return a relational program.", "grammar": E.PROGRAM_GUIDE,
                "dispatch_id": "test/request"}

    def test_real_chat_recipe_and_exact_native_request_binding(self):
        model, lm = self.adapter()
        ids = lm.encode("raw instructions")
        result = lm.generate([(ids, "greedy", None)], (), 128, batch=1)
        request = model.calls[0][0]
        self.assertEqual(request["prompt"], "<user>raw instructions</user><assistant>")
        self.assertEqual(request["input_ids"], ids)
        self.assertEqual(request["method"], "prlm_zero")
        self.assertEqual(request["invocation"]["weights"], [0, 0])
        self.assertEqual(request["invocation"]["scale"], 256)
        self.assertEqual(request["invocation"]["repetition_window"], 64)
        self.assertEqual(request["audit_steps"], [0])
        self.assertEqual(len(result[0][0]), len(result[0][1]))
        self.assertEqual([event["kind"] for event in self.events], ["inference-start", "inference-completed"])

    def test_constrained_provider_passes_one_envelope_and_records_its_schema(self):
        model, lm = self.adapter()
        provider = H.ProgramProvider(lm, max_new=256, context_window=100000,
                                     frontend="json_constrained",
                                     table=G.trie({1: b"{", 2: b"}"}), eos_ids=(0,))
        observation = provider.propose(self.public_request())
        self.assertEqual(len(model.constraints), 1)
        constraint = model.constraints[0]
        self.assertEqual(constraint.schema, G.RELATIONS)
        recorded = [event["request"]["constraint"] for event in self.events
                    if event["kind"] == "inference-start"]
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0]["schema"], G.RELATIONS)
        self.assertEqual(recorded[0]["digest"], constraint.digest)
        self.assertIsNone(lm.constraint)

    def test_program_observation_retains_effective_prompt_tokens_and_native_evidence(self):
        program = {"kind": "relations", "nodes": {}, "metrics": {"result": {"input": "rows"}}}
        model, lm = self.adapter(R.canonical(program))
        provider = H.ProgramProvider(lm, max_new=256, context_window=100000)
        request = self.public_request()
        observation = provider.propose(request)
        self.assertIsInstance(observation, H.NativeObservation)
        self.assertEqual(observation.answer, R.canonical(program))
        self.assertEqual(observation.raw_prompt, P.PROMPT + R.canonical(request)
                         + "\nReturn one complete plain JSON program. Include every required root field. "
                           "Do not use Markdown fences.\nPROGRAM_JSON:\n")
        self.assertEqual(observation.input_token_ids, model.encode(observation.effective_prompt))
        self.assertEqual(observation.generated_token_ids[-1], 0)
        self.assertEqual(observation.consumed_cost, len(model.encode(observation.answer)) + 1)
        self.assertEqual(observation.native["steps"], observation.consumed_cost)
        self.assertEqual(observation.generation_id, "generation-000001")
        self.assertEqual(observation.provider_metadata["identity"]["model_inputs"]["actual_decoder"], H.DECODER)

    def test_direct_provider_uses_same_physical_decoder_and_public_information(self):
        model, lm = self.adapter()
        case = B.population("DEV")[0]
        request = B.direct_request(case, case["states"][0], "test/direct")
        provider = H.DirectProvider(lm, max_new=128)
        observed = provider.propose(request)
        self.assertEqual(observed.raw_prompt, H.DIRECT_PROMPT + R.canonical(request) + "\nANSWER_JSON:\n")
        self.assertEqual(observed.answer, '{"result":[]}')
        self.assertEqual(observed.consumed_cost, len(observed.generated_token_ids))
        self.assertEqual(model.calls[0][0]["method"], "prlm_zero")
        self.assertEqual(model.calls[0][0]["invocation"]["max_new"], 128)
        with self.assertRaisesRegex(ValueError, "public request"):
            provider.propose({**request, "gold": {"secret": True}})
        self.assertEqual(len(model.calls), 1)

    def test_prompt_binding_cannot_be_reused_after_a_different_encode(self):
        model, lm = self.adapter()
        first = lm.encode("first")
        lm.encode("second")
        with self.assertRaisesRegex(ValueError, "binding"):
            lm.generate([(first, "greedy", None)], (), 128)
        self.assertEqual(model.calls, [])

    def test_identity_and_template_mutation_are_detected(self):
        model, lm = self.adapter()
        identity = lm.inputs
        identity["model"]["revision"] = "externally edited copy"
        self.assertEqual(lm.inputs["model"]["revision"], "test")
        model.inputs["revision"] = "actual mutation"
        with self.assertRaisesRegex(ValueError, "identity changed"):
            lm.encode("prompt")
        model.inputs["revision"] = "test"
        model.tok.template = "changed"
        with self.assertRaisesRegex(ValueError, "template changed"):
            lm.encode("prompt")

    def test_deadline_prevents_dispatch_without_inventing_a_call(self):
        model, lm = self.adapter()
        ids = lm.encode("prompt")
        lm.deadline = time.monotonic() - 1
        with self.assertRaises(TimeoutError):
            lm.generate([(ids, "greedy", None)], (), 128)
        self.assertEqual(model.calls, [])
        self.assertEqual(self.events, [])
        self.assertTrue(lm.deadline_interrupted)

    def test_interrupted_generation_preserves_partial_trace_and_counter_deltas(self):
        model, lm = self.adapter(failure=True)
        ids = lm.encode("prompt")
        with self.assertRaises(TimeoutError):
            lm.generate([(ids, "greedy", None)], (), 128)
        self.assertEqual([event["kind"] for event in self.events], ["inference-start", "inference-failed"])
        failed = self.events[-1]
        self.assertEqual(failed["after"]["generated_tokens"] - failed["before"]["generated_tokens"], 1)
        self.assertTrue((self.root / failed["partial_trace"]["path"]).is_file())
        self.assertNotIn("result", failed)
        self.assertFalse(failed["deadline_interrupted"])

    def test_nonfixed_batch_sampling_and_unknown_token_binding_are_refused(self):
        _, lm = self.adapter()
        ids = lm.encode("prompt")
        for requests, stops, batch in [([(ids, "sample", 2)], (), 1),
                                       ([(ids, "greedy", None)], ("stop",), 1),
                                       ([(ids, "greedy", None)] * 2, (), 2)]:
            with self.subTest(batch=batch, stops=stops), self.assertRaises(ValueError):
                lm.generate(requests, stops, 128, batch=batch)

    def test_checkpoint_is_reopenable_after_each_record(self):
        checkpoint = H.Checkpoint(self.root / "records.jsonl")
        try:
            checkpoint({"step": 1})
            self.assertEqual(json.loads(checkpoint.path.read_text()), {"step": 1})
            checkpoint({"step": 2})
            self.assertEqual([json.loads(line)["step"] for line in checkpoint.path.read_text().splitlines()], [1, 2])
        finally:
            checkpoint.close()
        with self.assertRaises(FileExistsError):
            H.Checkpoint(checkpoint.path)

    def test_frozen_model_and_decoder_configuration_are_required(self):
        contract = json.loads((Path(__file__).resolve().parents[1] /
            "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json").read_text())
        self.assertEqual(H.model_spec(contract)["revision"], H.MODEL_REVISION)
        for field, wrong in [("revision", "main"), ("dtype", "float32"), ("max_new_program", 4096)]:
            bad = deepcopy(contract)
            bad["model"][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                H.model_spec(bad)

    def test_load_failure_retains_every_evaluation_cell(self):
        contract = Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        def unavailable(spec, output, deadline):
            raise RuntimeError("explicit CPU-only failure fixture")
        with patch.object(H, "source_manifest", return_value={"files_sha256": {"fixture": "constant"}}):
            config, report = H.run(self.root / "run", "eval", 60, contract, loader=unavailable)
        self.assertEqual(config["status"], "load_failed")
        self.assertEqual(len(report["records"]), 18 * 8 * 5)
        for method in B.METHODS:
            self.assertEqual(report["summary"]["methods"][method]["not_run_states"], 144)
            self.assertEqual(report["summary"]["methods"][method]["provider_calls"], 0)
        self.assertEqual((self.root / "run" / "inference.jsonl").read_text(), "")
        self.assertTrue((self.root / "run" / "RESULTS.json").is_file())

    def test_development_phase_only_visits_six_initial_snapshots(self):
        contract = Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        def unavailable(spec, output, deadline):
            raise RuntimeError("explicit CPU-only failure fixture")
        with patch.object(H, "source_manifest", return_value={"files_sha256": {"fixture": "constant"}}):
            config, report = H.run(self.root / "dev", "dev", 60, contract, loader=unavailable)
        self.assertEqual(config["methods"], ["retained_repair"])
        self.assertEqual(config["states_per_case"], [1] * 6)
        self.assertEqual(len(report["records"]), 12)
        self.assertTrue(all(row["split"] == "DEV" and row["state"] == 0 for row in report["records"]))

    def test_final_cell_timeout_is_incomplete_without_a_following_deadline_cell(self):
        contract = Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        clock = [0.0]
        class FinalTimeout(Model):
            def generate(self, requests, output, *, deadline):
                clock[0] = deadline + 1
                raise TimeoutError("fixture final-cell token deadline")
        def driver(program_factory, direct_factory, **kwargs):
            self.assertFalse(kwargs["stop_requested"]())
            provider = program_factory("retained_repair", {}, 0)
            with self.assertRaises(TimeoutError):
                provider.propose(self.public_request())
            # Work may wrap the failure as ProviderPending; there is no later
            # state on which the benchmark can observe stop_requested again.
            return {"records": [{"status": "error"}], "summary": {}, "attempts": []}
        with patch.object(H.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(H.B, "run", side_effect=driver), \
             patch.object(H, "source_manifest", return_value={"files_sha256": {"fixture": "constant"}}):
            config, _ = H.run(self.root / "last-timeout", "dev", 60, contract,
                              loader=lambda *_: FinalTimeout())
        self.assertEqual(config["status"], "incomplete")
        self.assertTrue(config["deadline_interrupted"])
        events = [json.loads(line) for line in (self.root / "last-timeout" / "inference.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["kind"], "inference-failed")
        self.assertTrue(events[-1]["deadline_interrupted"])

    def test_late_finalization_alone_does_not_make_a_complete_run_incomplete(self):
        contract = Path(__file__).resolve().parents[1] / "tasks/EXECUTABLE_RELATIONS_EXPERIMENT.json"
        for requested in (False, True):
            with self.subTest(stop_requested=requested):
                clock = [0.0]
                def driver(*args, **kwargs):
                    clock[0] = 61.0
                    if requested:
                        self.assertTrue(kwargs["stop_requested"]())
                    return {"records": [{"status": "needs_model" if requested else "ready"}],
                            "summary": {}, "attempts": []}
                with patch.object(H.time, "monotonic", side_effect=lambda: clock[0]), \
                     patch.object(H.B, "run", side_effect=driver), \
                     patch.object(H, "source_manifest", return_value={"files_sha256": {"fixture": "constant"}}):
                    config, _ = H.run(self.root / ("late-" + str(requested)), "dev", 60,
                                      contract, loader=lambda *_: Model())
                self.assertTrue(config["deadline_reached"])
                self.assertEqual(config["deadline_interrupted"], requested)
                self.assertEqual(config["status"], "incomplete" if requested else "completed")


if __name__ == "__main__":
    unittest.main()
