"""LM-shaped controls test the real adapter, without neural/GPU performance claims."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import executable_work as W
import executable_work_provider as L
import incremental_runtime as R
from incremental_journal import Journal
import selective_policy as S


PROGRAM = {"metrics": {"total": ["mul", ["read", "x"], ["read", "y"]]}, "constraints": []}


def request():
    return {"schema": W.SCHEMA, "intent": "Multiply x by y exactly.",
            "inputs": {"x": {"present": True, "value": 7}, "y": {"present": True, "value": 9}},
            "outputs": ["total"], "output_format": "One program JSON object.",
            "grammar": deepcopy(W.PROGRAM_GUIDE), "dispatch_id": "dispatch-1"}


class LMControl:
    """Implements gpu_gen.LM's actual callable shapes; it is not a neural model."""
    def __init__(self, tokens=None, text=None):
        self.inputs = {"repo": "local/protocol-control", "commit": "test-revision",
                       "weights_sha256": {"control": "abc"}, "tokenizer_revision": "test-tokenizer"}
        self.tokens = [31, 32, 151645] if tokens is None else tokens
        self.text = json.dumps(PROGRAM) if text is None else text
        self.encode_calls, self.generate_calls, self.decode_calls = [], [], []
        self.encode_hook = self.generate_hook = self.decode_hook = None
        self.prompt_ids = [1, 2, 3, 4, 5]
        self.result = None

    def encode(self, text):
        self.encode_calls.append(text)
        if self.encode_hook:
            self.encode_hook(self)
        return list(self.prompt_ids)

    def generate(self, items, stops, max_new, batch=64):
        self.generate_calls.append(deepcopy((items, stops, max_new, batch)))
        if self.generate_hook:
            self.generate_hook(self)
        if self.result is not None:
            return self.result
        return [(list(self.tokens), [(0.5, 0.25, -0.1, True, False) for _ in self.tokens])]

    def decode(self, ids):
        self.decode_calls.append(list(ids))
        if self.decode_hook:
            self.decode_hook(self)
        return self.text


class LMProviderTests(unittest.TestCase):
    def test_one_greedy_call_retains_prompt_tokens_and_full_cost(self):
        lm = LMControl()
        provider = L.LMProvider(lm, max_new=16, stops=("STOP",), context_window=21)
        observation = provider.propose(request())
        self.assertIsInstance(observation, S.Observation)
        self.assertEqual(observation.status, "ok")
        self.assertEqual(observation.consumed_cost, 3)  # Includes decoded-away EOS.
        self.assertEqual(provider.cost_unit, "generated_tokens")
        self.assertEqual(provider.max_cost, 16)
        self.assertEqual(lm.generate_calls, [([([1, 2, 3, 4, 5], "greedy", None)], ("STOP",), 16, 1)])
        record = asdict(observation)
        self.assertEqual(record["generated_token_ids"], [31, 32, 151645])
        self.assertEqual(record["input_token_ids"], [1, 2, 3, 4, 5])
        self.assertEqual(record["public_request"], request())
        self.assertIn(R.canonical(request()["grammar"]), record["raw_prompt"])
        self.assertEqual(record["provider_metadata"]["identity"], provider.identity)
        self.assertEqual(R.clone(record), record)

    def test_identity_binds_model_tokenizer_decoder_limits_and_is_defensive(self):
        lm = LMControl()
        provider = L.LMProvider(lm, max_new=8, context_window=16)
        identity = provider.identity
        self.assertEqual(identity["model_inputs"], lm.inputs)
        self.assertEqual(identity["tokenizer"]["provenance"], "model_inputs")
        self.assertEqual(identity["adapter_sha256"], L.SOURCE_SHA256)
        self.assertEqual(identity["decoder"], {"mode": "greedy", "seed": None, "batch": 1,
                                               "max_new": 8, "stops": []})
        identity["model_inputs"]["commit"] = "changed externally"
        self.assertEqual(provider.identity["model_inputs"]["commit"], "test-revision")
        self.assertNotEqual(provider.identity, L.LMProvider(lm, max_new=9).identity)

    def test_gpu_model_version_metadata_has_exact_json_provenance(self):
        class ModelVersion(str):
            pass
        lm = LMControl()
        lm.inputs["torch"] = ModelVersion("2.8.0")
        provider = L.LMProvider(lm)
        self.assertIs(type(provider.identity["model_inputs"]["torch"]), str)
        self.assertEqual(provider.propose(request()).status, "ok")
        lm.inputs["torch"] = ModelVersion("2.9.0")
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            provider.propose(request())

    def test_prompt_is_deterministic_and_private_fields_refuse_before_inference(self):
        lm = LMControl()
        provider = L.LMProvider(lm)
        first = provider.propose(request())
        second = provider.propose(request())
        self.assertEqual(first.raw_prompt, second.raw_prompt)
        self.assertEqual(first.evidence_id, second.evidence_id)
        secret = request()
        secret["checker"] = {"answer_key": "hidden-answer"}
        with self.assertRaisesRegex(ValueError, "public work request"):
            provider.propose(secret)
        self.assertEqual(len(lm.generate_calls), 2)
        self.assertTrue(all("hidden-answer" not in text for text in lm.encode_calls))

    def test_model_identity_mutation_refuses_before_or_after_each_stage(self):
        for stage in ("before", "encode", "generate", "decode"):
            with self.subTest(stage=stage):
                lm = LMControl()
                provider = L.LMProvider(lm)
                def mutate(model):
                    model.inputs["tokenizer_revision"] = "changed"
                if stage == "before":
                    mutate(lm)
                else:
                    setattr(lm, stage + "_hook", mutate)
                with self.assertRaisesRegex(ValueError, "provenance changed"):
                    provider.propose(request())
                self.assertEqual(len(lm.generate_calls), int(stage in ("generate", "decode")))

    def test_context_allowance_includes_prompt_and_generation(self):
        lm = LMControl()
        provider = L.LMProvider(lm, max_new=8, context_window=12)
        with self.assertRaisesRegex(ValueError, "context window"):
            provider.propose(request())
        self.assertEqual(lm.generate_calls, [])
        lm.m = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=12))
        inferred = L.LMProvider(lm, max_new=8)
        self.assertEqual(inferred.identity["context_window"], 12)
        with self.assertRaises(ValueError):
            inferred.propose(request())

    def test_known_overrun_is_invalid_and_never_clamped(self):
        lm = LMControl(tokens=[1, 2, 3, 4])
        provider = L.LMProvider(lm, max_new=3)
        observed = provider.propose(request())
        self.assertEqual(observed.status, "invalid")
        self.assertEqual(observed.consumed_cost, 4)
        self.assertTrue(observed.provider_metadata["bound_exceeded"])
        self.assertEqual(observed.generated_token_ids, [1, 2, 3, 4])
        with self.assertRaises(S.ContractViolation):
            S.validate_observation(observed, provider.max_cost)

    def test_malformed_generated_tokens_or_shape_raise_after_one_invocation(self):
        bad_results = [[([True], [None])], [([-1], [None])], [([1.0], [None])],
                       [([1 << 63], [None])], [("tokens", [None])], [],
                       [([], []), ([], [])], [([1], [])], [([1], [(float("nan"),)])]]
        for result in bad_results:
            with self.subTest(result=result):
                lm = LMControl()
                lm.result = result
                with self.assertRaises(ValueError):
                    L.LMProvider(lm).propose(request())
                self.assertEqual(len(lm.generate_calls), 1)

    def test_decode_and_generation_errors_propagate_without_zero_cost_result(self):
        for stage in ("generate", "decode"):
            with self.subTest(stage=stage):
                lm = LMControl()
                def fail(_):
                    raise RuntimeError("model connection lost")
                setattr(lm, stage + "_hook", fail)
                with self.assertRaisesRegex(RuntimeError, "connection lost"):
                    L.LMProvider(lm).propose(request())
                self.assertEqual(len(lm.generate_calls), 1)

    def test_empty_text_preserves_observed_token_cost(self):
        for tokens in ([], [151645]):
            with self.subTest(tokens=tokens):
                lm = LMControl(tokens=tokens, text="")
                observed = L.LMProvider(lm).propose(request())
                self.assertEqual(observed.status, "invalid")
                self.assertEqual(observed.consumed_cost, len(tokens))
                self.assertIsNone(observed.answer_key)
                self.assertEqual(len(lm.generate_calls), 1)

    def test_invalid_configuration_and_prompt_tokens_never_invoke_generation(self):
        for options in ({"max_new": True}, {"max_new": 0}, {"stops": [""]},
                        {"stops": ["a", "a"]}, {"context_window": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                L.LMProvider(LMControl(), **options)
        for tokens in ([], [True], [-1]):
            lm = LMControl()
            lm.prompt_ids = tokens
            with self.assertRaises(ValueError):
                L.LMProvider(lm).propose(request())
            self.assertEqual(lm.generate_calls, [])

    def _work_fixture(self, directory, lm, max_new=16):
        registry = W.install(R.Registry())
        def independent(reader, bindings, metrics, parameters):
            expected = reader.get(bindings["x"]) * reader.get(bindings["y"])
            return {"accepted": metrics == {"total": expected}, "reason": "independent product"}
        W.register_checker(registry, "test.provider-product", "1", independent)
        journal = Journal(Path(directory) / "work.sqlite", registry)
        journal.create("live", "genesis", R.Runtime({"x": 7, "y": 9, "permit": True}, {}, registry))
        work = W.Work(journal, "live")
        work.bridge.actuator.configure("budget", {"generated_tokens": 100})
        work.configure("contract", "product", {
            "intent": "Multiply x by y exactly.", "inputs": {"x": "x", "y": "y"}, "outputs": ["total"],
            "checker": {"op": "test.provider-product", "version": "1", "params": {}}, "guards": ["permit"]})
        return journal, work, L.LMProvider(lm, max_new=max_new)

    def test_product_path_retains_neural_interface_sidecar_and_reuses_program(self):
        with tempfile.TemporaryDirectory() as directory:
            lm = LMControl()
            journal, work, provider = self._work_fixture(directory, lm)
            result = work.answer("product", provider)
            self.assertEqual(result.value["answer"], {"total": 63})
            journal.commit("live", "new-input", expected_head=journal.head("live").event_id, updates={"x": 11})
            self.assertEqual(work.answer("product", provider).value["answer"], {"total": 99})
            self.assertEqual(len(lm.generate_calls), 1)
            facts = journal.checkout("live").export()["facts"]
            origins = [value for key, value in facts.items() if key.startswith(R.canonical(work.namespace) + "/origin/")]
            self.assertEqual(len(origins), 1)
            self.assertEqual(origins[0]["generated_token_ids"], [31, 32, 151645])
            self.assertEqual(origins[0]["raw_prompt"], lm.encode_calls[0])
            self.assertEqual(work.bridge.actuator.status()["resources"]["generated_tokens"]["spent"], 3)

    def test_product_records_observed_overrun_charge(self):
        with tempfile.TemporaryDirectory() as directory:
            lm = LMControl(tokens=[1, 2, 3, 4])
            _, work, provider = self._work_fixture(directory, lm, max_new=3)
            result = work.answer("product", provider)
            self.assertNotEqual(result.value["status"], "ready")
            resources = work.bridge.actuator.status()["resources"]["generated_tokens"]
            self.assertEqual(resources["spent"], 4)
            self.assertEqual(resources["held"], 0)

    def test_product_post_invocation_failure_retains_reservation_and_never_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            lm = LMControl(tokens=[True])
            _, work, provider = self._work_fixture(directory, lm)
            with self.assertRaises(W.ProviderPending):
                work.answer("product", provider)
            with self.assertRaises(W.ProviderPending):
                work.answer("product", provider)
            self.assertEqual(len(lm.generate_calls), 1)
            resources = work.bridge.actuator.status()["resources"]["generated_tokens"]
            self.assertEqual(resources["spent"], 0)
            self.assertEqual(resources["held"], 16)


if __name__ == "__main__":
    unittest.main()
