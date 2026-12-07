"""Real Torch/Idol execution through the shared observation and resource Journal.

The tiny injected causal language model is a local integration fixture, never
an empirical Hugging Face result. No model download or network is involved.
"""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import time

import numpy as np
import torch

import idol_inference as H
import idol_native as N
import idol_prlm_experiment as EX
import incremental_runtime as R
from reactive_execution import Refused


class TinyTokenizer:
    symbols = " abcde!~"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[self.symbols.index(char) for char in text])

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.symbols[int(token)] for token in tokens)


class TinyCausalLM(torch.nn.Module):
    """A deterministic eight-token neural bigram LM with an explicit EOS row."""
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 8)
        self.projection = torch.nn.Linear(8, 8, bias=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.eye(8))
            logits = torch.tensor([-10.0, 3.25, 3.20, 3.00, 2.75, -2.0, -3.0, -4.0]).repeat(8, 1)
            logits[6, 7] = 10.0
            self.projection.weight.copy_(logits.T)
        self.calls = []

    def forward(self, *, input_ids, attention_mask, position_ids, use_cache,
                logits_to_keep, past_key_values=None):
        self.calls.append({"ids": input_ids.tolist(), "mask": attention_mask.tolist(),
                           "positions": position_ids.tolist(), "cached": past_key_values is not None})
        assert use_cache and logits_to_keep == 1
        logits = self.projection(self.embedding(input_ids))[:, -1:]
        return SimpleNamespace(logits=logits, past_key_values=len(self.calls))


def invocation(method, *, seed=17, maximum=4, stops=None):
    return {"max_new": maximum, "seed": seed, "temperature": 0.8,
            "scale": 100, "weights": [40, 80] if method == "prlm_axes" else [0, 0],
            "repetition_window": 64, "stops": [] if stops is None else stops}


class IdolInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = N.Selector()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="prlm-idol-inference-", dir="/tmp")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        metadata = {"repo": "local-tiny-causal-fixture", "revision": "test-v1", "dtype": "float32",
                    "files_sha256": {"weights": "fixture", "tokenizer": "fixture"},
                    "eos_ids": [7], "max_context_tokens": 64,
                    "native": self.selector.identity, "adapter_sha256": H.SOURCE_SHA256}
        self.neural = TinyCausalLM().eval()
        self.model = H.Model(self.neural, TinyTokenizer(), metadata, self.selector, device="cpu")
        self.models = {"tiny": self.model}

    def request(self, method, *, name=None, prompt="a", seed=17, maximum=4, stops=None):
        return {"run_id": name or method, "method": method, "prompt": prompt,
                "input_ids": self.model.encode(prompt), "audit_steps": [0],
                "invocation": invocation(method, seed=seed, maximum=maximum, stops=stops)}

    def session(self, name="session", maximum=4):
        return H.Session(self.root / (name + ".sqlite"),
                         {"question_id": name, "problem": "a"}, self.models, "a", maximum)

    def configured(self, session, method="prlm_axes", attempt="first"):
        request = self.request(method, name=attempt)
        slot = "tiny:" + method
        packet = session.configure(slot, "tiny", request["invocation"], {"id": "batch:" + attempt, "row": 0})
        request.update(prompt=packet["prompt"], input_ids=packet["input_ids"])
        return slot, request

    def execute(self, session, slot, request, attempt="first"):
        prepared, claim = session.prepare(slot, attempt, "tiny")
        result = self.model.generate([request], self.root)[0]
        row = {**request, **result, "answer": result["text"], "status": "ok"}
        settled = session.settle(slot, attempt, prepared, claim, row)
        return prepared, claim, row, settled

    def test_framework_metadata_is_normalized_before_journal_admission(self):
        class FrameworkVersion(str):
            pass
        metadata = {**self.model.inputs, "torch": torch.__version__,
                    "transformers": FrameworkVersion("4.57.6")}
        with self.assertRaises(R.ContractError):
            R.clone(metadata)
        model = H.Model(self.neural, TinyTokenizer(), metadata, self.selector, device="cpu")
        self.assertIs(type(model.inputs["torch"]), str)
        self.assertIs(type(model.inputs["transformers"]), str)
        self.assertEqual(R.clone(model.inputs), model.inputs)
        session = H.Session(self.root / "framework-metadata.sqlite",
            {"question_id": "framework-metadata", "problem": "a"}, {"tiny": model}, "a", 4)
        self.assertEqual(session.packet("tiny")["input_ids"], model.encode("a"))

    def test_four_modes_execute_neural_forward_and_native_full_vocabulary_traces(self):
        requests = [self.request(method) for method in H.METHODS]
        results = self.model.generate(requests, self.root)
        by_method = dict(zip(H.METHODS, results))
        self.assertEqual(by_method["greedy"]["output_ids"], [1, 1, 1, 1])
        self.assertEqual(by_method["prlm_zero"]["output_ids"], by_method["greedy"]["output_ids"])
        self.assertNotEqual(by_method["prlm_axes"]["output_ids"], by_method["greedy"]["output_ids"])
        self.assertEqual(self.model.forward_calls, len(self.neural.calls))
        self.assertEqual(self.model.forward_calls, 4)
        self.assertEqual(self.model.generated_tokens, 16)
        for request, result in zip(requests, results):
            self.assertEqual(result["stop_reason"], "max_new")
            self.assertEqual(result["metrics"]["batch_model_forward_passes"], 4)
            self.assertEqual(result["metrics"]["batch_padded_token_positions"], 16)
            self.assertEqual(result["metrics"]["model_forward_passes"], 4)
            if request["method"].startswith("prlm_"):
                native = result["native"]
                trace_path = self.root / native["trace_path"]
                self.assertEqual(H.file_hash(trace_path), native["trace_sha256"])
                traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
                self.assertEqual(native["steps"], 4)
                self.assertEqual(native["mismatches"], 0)
                self.assertEqual(native["audit_steps"], [0])
                for step, trace in enumerate(traces):
                    self.assertTrue(trace["oracle_equal"])
                    self.assertEqual(trace["selection"]["visited"], 8)
                    self.assertEqual(trace["selection"]["token"], result["output_ids"][step])
                    self.assertEqual(trace["prefix_sha256"], H.token_hash(request["input_ids"] + result["output_ids"][:step]))
                raw = gzip.decompress((self.root / traces[0]["raw_base_path"]).read_bytes())
                self.assertEqual(hashlib.sha256(raw).hexdigest(), traces[0]["base_sha256"])
                self.assertEqual(np.frombuffer(raw, dtype="<i4").tolist(), [-1000, 325, 320, 300, 275, -200, -300, -400])
            else:
                self.assertIsNone(result["native"])

    def test_padding_early_eos_and_per_row_charges_are_distinct_from_batch_work(self):
        requests = [self.request("greedy", name="eos", prompt="!", maximum=3),
                    self.request("prlm_zero", name="long", prompt="aba", maximum=3)]
        early, long = self.model.generate(requests, self.root)
        self.assertEqual(early["output_ids"], [7])
        self.assertEqual((early["text"], early["stop_reason"]), ("", "eos"))
        self.assertEqual(long["output_ids"], [1, 1, 1])
        self.assertEqual(self.model.generated_tokens, 4)
        self.assertEqual(self.model.forward_calls, 3)
        self.assertEqual(self.neural.calls[0]["mask"], [[0, 0, 1], [1, 1, 1]])
        self.assertEqual(self.neural.calls[0]["positions"], [[0, 0, 0], [0, 1, 2]])
        for result, logical in ((early, 1), (long, 3)):
            metrics = result["metrics"]
            self.assertEqual(metrics["model_forward_passes"], logical)
            self.assertEqual(metrics["batch_model_forward_passes"], 3)
            self.assertEqual(metrics["batch_padded_token_positions"], 10)
            self.assertEqual(metrics["generation_seconds"] * 2, metrics["batch_wall_seconds"])

    def test_sampling_seed_and_stop_are_executable_invocation_inputs(self):
        one = self.model.generate([self.request("sample", name="first", seed=9321)], self.root)[0]
        two = self.model.generate([self.request("sample", name="again", seed=9321)], self.root)[0]
        self.assertEqual(one["output_ids"], two["output_ids"])
        self.assertTrue(all(0 <= token < 8 for token in one["output_ids"]))
        stopped = self.model.generate([self.request("greedy", name="stop", maximum=4, stops=["aa"])], self.root)[0]
        self.assertEqual(stopped["output_ids"], [1, 1])
        self.assertEqual(stopped["stop_reason"], "stop")

    def test_retained_step_reweights_in_idol_without_a_neural_call(self):
        request = self.request("prlm_zero", name="retained", maximum=2)
        result = self.model.generate([request], self.root)[0]
        trace = json.loads((self.root / result["native"]["trace_path"]).read_text().splitlines()[0])
        base = np.frombuffer(gzip.decompress((self.root / trace["raw_base_path"]).read_bytes()), dtype="<i4").astype(np.int64)
        features = H.axis_features(request["input_ids"], len(base))
        before = (self.model.forward_calls, self.model.generated_tokens, len(self.neural.calls))
        old = self.selector.select(base, features, np.array([0, 0], dtype=np.int64))
        revised = self.selector.select(base, features, np.array([40, 80], dtype=np.int64))
        self.assertEqual(old, trace["selection"])
        self.assertEqual((old["token"], revised["token"]), (1, 2))
        self.assertEqual(revised, H.reference_selection(base, features, np.array([40, 80], dtype=np.int64)))
        self.assertEqual((self.model.forward_calls, self.model.generated_tokens, len(self.neural.calls)), before)
        # This is only the retained prefix's next-token decision; no subsequent
        # logits are asserted to remain valid after choosing a different token.

    def test_fresh_claim_settlement_cache_restart_and_selection_share_one_ledger(self):
        session = self.session()
        slot, request = self.configured(session)
        prepared, claim, row, settled = self.execute(session, slot, request)
        self.assertEqual(settled["resources_before"]["generated_tokens"]["held"], 4)
        resources = settled["resources_after"]["generated_tokens"]
        self.assertEqual((resources["spent"], resources["held"]), (4, 0))
        calls = self.model.forward_calls
        cached = session.bridge.current(slot)
        self.assertEqual(cached.value["status"], "current")
        self.assertEqual(cached.value["observation"]["answer"], row["answer"])
        self.assertEqual((cached.value["logical_consumed_cost"], cached.value["new_consumed_cost"]), (4, 0))
        self.assertFalse(cached.value["independent_sample"])
        decision = session.selective(slot, "single")
        self.assertEqual(decision["decision"]["answer"], row["answer"])
        reopened = session.reopen()
        self.assertEqual(reopened.bridge.current(slot).value, cached.value)
        self.assertEqual(reopened.bridge.actuator.status()["resources"]["generated_tokens"], resources)
        self.assertEqual(reopened.settle(slot, "first", prepared, claim, row)["settlement"], settled["settlement"])
        with self.assertRaises(Refused):
            reopened.prepare(slot, "duplicate", "tiny")
        self.assertEqual(self.model.forward_calls, calls)
        self.assertEqual(R.canonical(reopened.journal.checkout("live").export()), R.canonical(reopened.journal.replay("live").export()))
        self.assertTrue(reopened.journal.audit_storage()["verified"])

    def test_unrelated_edit_reuses_and_source_change_blocks_before_neural_dispatch(self):
        session = self.session()
        slot, request = self.configured(session)
        self.execute(session, slot, request)
        cached = session.bridge.current(slot)
        calls = self.model.forward_calls
        session.edit("display-only", {"display": "expanded"})
        self.assertEqual(session.bridge.current(slot).evidence_identity, cached.evidence_identity)
        session.edit("new-source", {"problem": "b"})
        self.assertNotEqual(session.bridge.current(slot).value["status"], "current")
        with self.assertRaises((R.ContractError, Refused, ValueError)):
            session.prepare(slot, "stale-source", "tiny")
        self.assertEqual(self.model.forward_calls, calls)
        self.assertEqual(session.bridge.actuator.status()["resources"]["generated_tokens"]["held"], 0)

    def test_authority_revocation_between_prepare_and_claim_prevents_execution(self):
        session = self.session()
        slot, _ = self.configured(session)
        claim = session.bridge.claim
        def revoke(*args, **kwargs):
            session.edit("revoke-at-claim", {"allow": False})
            return claim(*args, **kwargs)
        with patch.object(session.bridge, "claim", side_effect=revoke):
            with self.assertRaises(Refused):
                session.prepare(slot, "revoked", "tiny")
        self.assertEqual(self.model.forward_calls, 0)
        resources = session.bridge.actuator.status()["resources"]["generated_tokens"]
        self.assertEqual(resources["spent"], 0)
        self.assertEqual(resources["held"], 4)

    def test_stale_policy_blocks_fresh_admission_until_recomputed(self):
        session = self.session()
        slot, _ = self.configured(session)
        domain = deepcopy(H.research_domain())
        domain["context"]["scope"] = "changed admitted domain"
        session.edit("policy-source-changed", {"domain": domain})
        self.assertEqual(session.policy.current("route").value["status"], "stale")
        with self.assertRaises(Refused):
            session.prepare(slot, "stale-policy", "tiny")
        self.assertEqual(self.model.forward_calls, 0)
        self.assertEqual(session.bridge.actuator.status()["resources"]["generated_tokens"]["held"], 0)
        session.policy.update("policy-recomputed", "route", domain_key="domain", query_key="query", guards=["allow"],
                              previous=session.initial_policy_sha256)
        session.prepare(slot, "current-policy", "tiny")
        self.assertEqual(session.bridge.actuator.status()["resources"]["generated_tokens"]["held"], 4)

    def test_closed_looking_fact_cannot_replace_policy_interpretation(self):
        session = self.session()
        slot, _ = self.configured(session)
        domain = deepcopy(H.research_domain())
        domain["context"]["scope"] = "changed admitted domain"
        session.edit("policy-source-changed", {"domain": domain})
        self.assertEqual(session.policy.current("route").value["status"], "stale")
        key = session.policy.key("current", "route")
        session.journal.commit("live", "forged-policy-view", expected_head=session.journal.head("live").event_id,
                               remove_definitions=[key], updates={key: {"status": "closed"}})
        with self.assertRaises((R.ContractError, Refused)):
            session.prepare(slot, "forged-policy", "tiny")
        self.assertEqual(self.model.forward_calls, 0)
        self.assertEqual(session.bridge.actuator.status()["resources"]["generated_tokens"]["held"], 0)

    def test_completed_row_must_match_durable_request_and_rejection_keeps_real_charge(self):
        for field in ("prompt", "input_ids", "invocation", "method", "model_key", "batch_identity", "forged-actions"):
            with self.subTest(field=field):
                attempt = "mismatch-" + field
                session = self.session(attempt)
                slot, request = self.configured(session, attempt=attempt)
                prepared, claim = session.prepare(slot, attempt, "tiny")
                result = self.model.generate([request], self.root)[0]
                row = {**request, **result, "answer": result["text"], "status": "ok"}
                if field == "prompt":
                    row["prompt"] = "b"
                elif field == "input_ids":
                    row["input_ids"] = [2]
                elif field == "invocation":
                    row["invocation"] = {**row["invocation"], "weights": [41, 80]}
                elif field == "method":
                    row["method"] = "greedy"
                elif field == "model_key":
                    row["model_key"] = "wrong-model"
                elif field == "batch_identity":
                    row["batch_identity"] = {"id": "another-batch"}
                else:
                    row.update(prompt="b", input_ids=[2])
                    prepared, claim = deepcopy(prepared), deepcopy(claim)
                    for record in (prepared, claim):
                        record["action"]["identity"]["invocation"]["request"].update(prompt="b", input_ids=[2])
                calls = self.model.forward_calls
                for _ in range(2):
                    with self.assertRaisesRegex(R.ContractError, "consumed work retained"):
                        session.settle(slot, attempt, prepared, claim, row)
                resources = session.bridge.actuator.status()["resources"]["generated_tokens"]
                self.assertEqual((resources["spent"], resources["held"]), (4, 0))
                self.assertEqual(session.bridge.current(slot).value["status"], "missing")
                state = session.journal.checkout("live").demand(session.bridge.key("attempt", attempt)).value
                self.assertFalse(state["result"]["admitted"])
                self.assertEqual(state["status"], "failed")
                self.assertEqual(self.model.forward_calls, calls)

    def test_mismatched_row_with_unknown_outcome_retains_original_liability(self):
        session = self.session()
        slot, request = self.configured(session)
        prepared, claim = session.prepare(slot, "first", "tiny")
        row = {**request, "prompt": "b", "output_ids": None, "status": "error", "answer": None}
        with self.assertRaisesRegex(R.ContractError, "consumed work retained"):
            session.settle(slot, "first", prepared, claim, row)
        resources = session.bridge.actuator.status()["resources"]["generated_tokens"]
        self.assertEqual((resources["spent"], resources["held"]), (0, 4))
        state = session.journal.checkout("live").demand(session.bridge.key("attempt", "first")).value
        self.assertTrue(state["result"]["liability_retained"])
        self.assertEqual(self.model.forward_calls, 0)

    def test_changed_driver_request_is_refused_before_neural_call(self):
        session = self.session()
        slot, request = self.configured(session)
        prepared, _ = session.prepare(slot, "first", "tiny")
        for update in ({"input_ids": [2]}, {"prompt": "b"}, {"method": "greedy"},
                       {"invocation": {**request["invocation"], "weights": [0, 0]}}):
            with self.subTest(update=update), self.assertRaises(R.ContractError):
                session.validate_request(prepared, {**request, **update})
        self.assertEqual(self.model.forward_calls, 0)

    def test_decoder_race_during_preflight_cancels_reservation_before_claim(self):
        session = self.session()
        slot, request = self.configured(session)
        prepare = session.bridge.prepare
        def revise(*args, **kwargs):
            session.edit("decoder-race", {"decoder/" + slot: {**request["invocation"], "weights": [0, 0]}})
            return prepare(*args, **kwargs)
        with patch.object(session.bridge, "prepare", side_effect=revise):
            with self.assertRaisesRegex(Refused, "changed during driver preflight"):
                session.prepare(slot, "raced", "tiny")
        resources = session.bridge.actuator.status()["resources"]["generated_tokens"]
        self.assertEqual((resources["spent"], resources["held"]), (0, 0))
        self.assertEqual(self.model.forward_calls, 0)

    def test_actual_experiment_controls_cover_storage_recovery_and_source_refresh(self):
        contract = {"smoke": {"max_new": 4},
                    "generation": {"gsm8k": {"max_new": 4, "stops": []}},
                    "methods": {"prlm_axes": {"weights": [40, 80]}}}
        experiment = SimpleNamespace(output=self.root, models=self.models, contract=contract,
                                     phase="smoke", deadline=time.monotonic() + 60)
        question = {"question_id": "controls", "problem": "a", "benchmark": "gsm8k", "gold": "irrelevant"}
        # The full production control path runs unchanged; only natural-language
        # prompting is mapped into the tiny tokenizer's supported vocabulary.
        with patch.object(EX, "prompt_for", side_effect=lambda q: "a" if q["problem"] == "a" else "b"):
            results = EX.controls(experiment, question)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["passed"])
        self.assertEqual(results[0]["reuse"]["new_model_forwards"], 0)
        self.assertEqual(results[0]["conditional_axis_reweight"]["new_model_forwards"], 0)
        self.assertTrue(results[0]["source_edit"]["warm_equals_cold_tokens"])
        self.assertTrue(results[0]["source_edit"]["known_settlement_recovered_without_generation"])
        self.assertEqual(results[0]["resources"]["generated_tokens"]["spent"], 8)
        self.assertEqual(results[0]["resources"]["generated_tokens"]["held"], 0)
        self.assertEqual(self.model.forward_calls, 12)
        self.assertEqual(self.model.generated_tokens, 12)
        retained = json.loads((self.root / "CONTROLS.json").read_text())
        self.assertTrue(retained["passed"])
        self.assertTrue((self.root / "controls" / "tiny" / "settlement-recovery.json").is_file())


if __name__ == "__main__":
    unittest.main()
