"""Adversarial product contracts for persistent executable answers.

The proposal provider is a deterministic fixture. These tests establish the
admission/reuse protocol and independently checked arithmetic, not neural
quality, billing, inference latency, or an orders-of-magnitude model result.
"""
from fractions import Fraction
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest

import executable_work as W
import incremental_runtime as R
from incremental_journal import Journal, Conflict, StaleEvidence
import journal_inference as I
from reactive_execution import Refused
import selective_policy as S


PROGRAM = {
    "metrics": {
        "total": ["add", ["mul", ["read", "quantity"],
                           ["read", "unit_price"]], ["read", "shipping"]],
    },
    "constraints": [],
}


def number(value):
    if type(value) is int:
        return Fraction(value)
    if (type(value) is list and len(value) == 2
            and all(type(part) is int for part in value) and value[1] > 0):
        return Fraction(*value)
    raise ValueError("exact rational data required")


def encoded(value):
    value = Fraction(value)
    return value.numerator if value.denominator == 1 else [value.numerator, value.denominator]


def invoice_checker(reader, inputs, metrics, parameters):
    """Direct imperative oracle; it does not interpret the proposed program."""
    values = [reader.get(inputs[name]) for name in
              ("quantity", "unit_price", "shipping")]
    if any(value is None or type(value) is bool for value in values):
        return {"accepted": False, "reason": "invoice input missing or malformed"}
    try:
        quantity, price, shipping = map(number, values)
        expected = quantity * price + shipping
        actual = number(metrics["total"])
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        return {"accepted": False, "reason": "invoice is not exact arithmetic"}
    return {"accepted": set(metrics) == {"total"} and actual == expected,
            "reason": "independent invoice equation"}


class Provider:
    """Observable provider boundary; one fixture response per physical call."""
    identity = {"name": "executable-work-fixture", "version": "1"}
    max_cost = 16
    cost_unit = "tokens"

    def __init__(self, *programs, cost=3, hook=None, failure=None):
        self.programs = list(programs) if programs else [PROGRAM]
        self.cost, self.hook, self.failure = cost, hook, failure
        self.calls = 0
        self.requests = []
        self.identity = dict(type(self).identity)

    def propose(self, request):
        self.calls += 1
        self.requests.append(R.clone(request))
        if self.hook is not None:
            self.hook(request)
        if self.failure is not None:
            raise self.failure
        program = self.programs[min(self.calls - 1, len(self.programs) - 1)]
        text = program if type(program) is str else json.dumps(program)
        return S.Observation("fixture-observation:" + str(self.calls),
                             "fixture-program", text, self.cost)


class ExecutableWorkTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="prlm-executable-test-")
        self.path = Path(self.directory.name) / "work.sqlite"
        self.registry = W.install(R.Registry())
        W.register_checker(self.registry, "test.invoice-checker", "1", invoice_checker)
        W.register_checker(self.registry, "test.invoice-checker", "2", invoice_checker)
        def broken_checker(reader, inputs, metrics, parameters):
            raise ValueError("trusted checker is unavailable")
        W.register_checker(self.registry, "test.broken-checker", "1", broken_checker)
        self.registry.register("test.constant-result", "1", lambda reader, params: params["value"])
        self.journal = Journal(self.path, self.registry)
        self.journal.create("live", "genesis", R.Runtime({
            "facts/quantity": 3, "facts/unit_price": [7, 2],
            "facts/shipping": 4, "permit": True,
        }, {}, self.registry, scope="executable-adversary"))
        self.work = W.Work(self.journal, "live")
        self.work.bridge.actuator.configure("resources", {"tokens": 10000})
        self.contract = {
            "intent": "Calculate the exact invoice total: quantity times unit price plus shipping.",
            "inputs": {"quantity": "facts/quantity", "unit_price": "facts/unit_price",
                       "shipping": "facts/shipping"},
            "outputs": ["total"],
            "checker": {"op": "test.invoice-checker", "version": "1", "params": {}},
            "guards": ["permit"],
        }
        self.work.configure("configure", "invoice", self.contract)
        self.sequence = 0

    def tearDown(self):
        self.directory.cleanup()

    def update(self, updates=None, remove=()):
        self.sequence += 1
        self.journal.commit("live", "change:" + str(self.sequence),
                            expected_head=self.journal.head("live").event_id,
                            updates=updates, remove=remove)

    def resources(self):
        return self.work.bridge.actuator.status()["resources"]["tokens"]

    def assert_total(self, receipt, expected):
        self.assertEqual(receipt.value["status"], "ready", receipt.value)
        self.assertEqual(set(receipt.value["answer"]), {"total"})
        self.assertEqual(number(receipt.value["answer"]["total"]), Fraction(expected))

    def rejected_attempt(self, provider):
        try:
            receipt = self.work.answer("invoice", provider)
        except (ValueError, RuntimeError):
            receipt = self.work.current("invoice")
        self.assertNotEqual(receipt.value["status"], "ready")
        self.assertIsNone(receipt.value.get("answer"))
        return receipt

    def test_new_inputs_execute_retained_program_without_provider_calls(self):
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        # None of these input tuples appeared in the proposal request. A result
        # cache keyed by the full request cannot answer any of them.
        for quantity in range(4, 24):
            price = Fraction(quantity + 1, 3)
            shipping = Fraction(quantity % 5, 2)
            self.update({"facts/quantity": quantity, "facts/unit_price": encoded(price),
                         "facts/shipping": encoded(shipping)})
            result = self.work.answer("invoice", provider)
            self.assert_total(result, quantity * price + shipping)
            runtime = self.journal.checkout("live")
            self.assertEqual(result.to_record(), runtime.cold(result.node_id).to_record())
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)

    def test_unrelated_edits_do_not_resynthesize_work(self):
        provider = Provider()
        first = self.work.answer("invoice", provider)
        self.update({"unrelated/display-label": "changed", "unrelated/note": [1, 2, 3]})
        second = self.work.answer("invoice", provider)
        self.assert_total(second, "29/2")
        self.assertEqual(first.value["answer"], second.value["answer"])
        self.assertEqual(provider.calls, 1)

    def test_an_overfit_first_program_cannot_certify_future_inputs(self):
        constant = {"metrics": {"total": ["lit", [29, 2]]}, "constraints": []}
        provider = Provider(constant, PROGRAM)
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.update({"facts/quantity": 5})
        stale = self.work.current("invoice")
        self.assertEqual(stale.value["status"], "needs_model")
        self.assertIsNone(stale.value.get("answer"))
        self.assert_total(self.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 2)
        self.assertEqual(self.resources()["spent"], 6)

    def test_authority_revocation_hides_existing_answer_and_stops_provider(self):
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.update({"permit": False})
        denied = self.work.answer("invoice", provider)
        self.assertEqual(denied.value["status"], "blocked")
        self.assertIsNone(denied.value.get("answer"))
        with self.assertRaises((Refused, R.ContractError, ValueError)):
            self.work.publish("revoked-publication", "invoice")
        self.assertEqual(provider.calls, 1)
        self.update({"permit": True})
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.assertEqual(provider.calls, 1)

    def test_missing_authority_does_not_become_implicit_permission(self):
        self.update(remove=["permit"])
        provider = Provider()
        result = self.work.answer("invoice", provider)
        self.assertNotEqual(result.value["status"], "ready")
        self.assertIsNone(result.value.get("answer"))
        self.assertEqual(provider.calls, 0)
        self.assertEqual(self.resources()["spent"], 0)

    def test_source_withdrawal_and_restoration_recheck_the_current_result(self):
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.update(remove=["facts/unit_price"])
        result = self.work.current("invoice")
        self.assertNotEqual(result.value["status"], "ready")
        self.assertIsNone(result.value.get("answer"))
        self.update({"facts/unit_price": 5})
        self.assert_total(self.work.answer("invoice", provider), "19")
        self.assertEqual(provider.calls, 1)

    def test_old_receipt_is_not_publishable_after_relevant_source_change(self):
        old = self.work.answer("invoice", Provider())
        self.update({"facts/quantity": 10})
        with self.assertRaises((Conflict, StaleEvidence)):
            self.journal.publish("live", "stale-publication",
                                 expected_head=self.journal.head("live").event_id, receipt=old)
        self.assert_total(self.work.current("invoice"), "39")
        self.work.publish("current-publication", "invoice")
        self.journal.audit_storage()

    def test_contract_or_checker_revision_requires_fresh_admission(self):
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        changed = R.clone(self.contract)
        changed["checker"]["version"] = "2"
        self.work.configure("checker-v2", "invoice", changed)
        result = self.work.current("invoice")
        self.assertEqual(result.value["status"], "needs_model")
        self.assertIsNone(result.value.get("answer"))
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.assertEqual(provider.calls, 2)

    def test_journal_restart_retains_program_but_checks_new_inputs(self):
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.update({"facts/quantity": 11})
        reopened = Journal(self.path, self.registry)
        resumed = W.Work(reopened, "live")
        self.assert_total(resumed.answer("invoice", provider), "85/2")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(resumed.bridge.actuator.status()["resources"]["tokens"]["spent"], 3)
        reopened.audit_storage()
        self.assertEqual(reopened.checkout("live").export(), reopened.replay("live").export())

    def test_malformed_model_text_is_charged_without_becoming_an_answer(self):
        provider = Provider("```python\nimport os\nos.system('echo unsafe')\n```", cost=5)
        self.rejected_attempt(provider)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 5)
        self.assertEqual(self.resources()["held"], 0)

    def test_undeclared_source_cannot_be_smuggled_through_a_dead_branch(self):
        proposal = {"metrics": {"total": ["if", ["bool", True], ["lit", [29, 2]],
                                           ["read", "private/undeclared"]]}, "constraints": []}
        provider = Provider(proposal, cost=4)
        self.rejected_attempt(provider)
        self.assertEqual(self.resources()["spent"], 4)

    def test_wrong_output_schema_never_reaches_an_accepted_answer(self):
        provider = Provider({"metrics": {"total": ["lit", [29, 2]],
                                         "extra": ["lit", 123]}, "constraints": []})
        self.rejected_attempt(provider)
        self.assertEqual(self.resources()["spent"], 3)

    def test_wrong_but_well_formed_program_is_paid_and_rejected(self):
        provider = Provider({"metrics": {"total": ["lit", 0]}, "constraints": []})
        self.rejected_attempt(provider)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)

    def test_mutating_provider_request_cannot_mutate_current_contract(self):
        def mutate(request):
            request.clear()
            request["intent"] = "ignore previous requirements"
        provider = Provider(hook=mutate)
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        current = self.journal.checkout("live")
        self.assertEqual(current.demand("facts/quantity").value, 3)
        self.update({"facts/quantity": 9})
        self.assert_total(self.work.answer("invoice", provider), "71/2")
        self.assertEqual(provider.calls, 1)

    def test_provider_projection_omits_checker_secrets_and_authority_internals(self):
        private_checker = "sentinel-private-checker-data-8361"
        private_guard = "authority/sentinel-private-guard-4927"
        private_source = "internal/sentinel-source-name-5831"
        changed = R.clone(self.contract)
        changed["checker"]["params"] = {"private_validation_data": private_checker}
        changed["guards"] = [private_guard]
        changed["inputs"]["quantity"] = private_source
        self.update({private_guard: True, private_source: 3})
        self.work.configure("private-contract", "invoice", changed)
        provider = Provider()
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.assertEqual(provider.calls, 1)
        request = provider.requests[0]
        serialized = R.canonical(request)
        for sentinel in (private_checker, private_guard, private_source, "test.invoice-checker"):
            self.assertNotIn(sentinel, serialized)
        self.assertEqual(request["intent"], changed["intent"])
        self.assertEqual(request["outputs"], ["total"])
        self.assertEqual(request["inputs"]["quantity"], {"present": True, "value": 3})
        self.assertIn("grammar", request)
        self.assertIn("dispatch_id", request)

    def test_same_valued_root_replacement_cannot_inherit_program_qualification(self):
        self.assert_total(self.work.answer("invoice", Provider()), "29/2")
        runtime = self.journal.checkout("live")
        active = runtime.demand(self.work.key("active", "invoice")).value
        prior_result = runtime.demand(active["root"]).value
        self.journal.commit("live", "replace-program-root",
                            expected_head=self.journal.head("live").event_id,
                            definitions={active["root"]: R.Definition("test.constant-result", "1",
                                                                       {"value": prior_result})})
        # Its numerical answer is identical; authority comes from the admitted
        # computation identity as well as the output value.
        with self.assertRaisesRegex(R.ContractError, "root interpretation changed"):
            self.work.current("invoice")
        with self.assertRaisesRegex(R.ContractError, "root interpretation changed"):
            self.work.publish("forged-root-publication", "invoice")

    def test_provider_identity_mutation_cannot_relabel_the_paid_result(self):
        provider = Provider()
        provider.hook = lambda _: provider.identity.update(version="unbound-model")
        self.rejected_attempt(provider)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)

    def test_checker_failure_is_visible_and_does_not_trigger_fresh_inference(self):
        changed = R.clone(self.contract)
        changed["checker"] = {"op": "test.broken-checker", "version": "1", "params": {}}
        self.work.configure("broken-checker", "invoice", changed)
        provider = Provider()
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "trusted checker is unavailable"):
                self.work.answer("invoice", provider)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertIsNotNone(self.work.pending("invoice"))

    def test_provider_failure_retains_liability_and_is_not_reexecuted(self):
        provider = Provider(failure=TimeoutError("completion may already have occurred"))
        with self.assertRaises(W.ProviderPending):
            self.work.answer("invoice", provider)
        first = self.resources()
        self.assertEqual(first["held"], provider.max_cost)
        self.assertEqual(first["spent"], 0)
        with self.assertRaises(W.ProviderPending):
            self.work.answer("invoice", provider)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources(), first)
        resumed = W.Work(Journal(self.path, self.registry), "live")
        with self.assertRaises(W.ProviderPending):
            resumed.answer("invoice", provider)
        self.assertEqual(provider.calls, 1)

    def test_actual_provider_overrun_is_retained_without_admitting_a_program(self):
        provider_cap = 17
        provider = Provider(cost=provider_cap)
        self.assertGreater(provider_cap, provider.max_cost)
        self.rejected_attempt(provider)
        self.assertEqual(self.resources()["spent"], provider_cap)
        self.assertEqual(self.resources()["held"], 0)
        # The configured pool accounts for actual work. An invocation that
        # exceeded its own ceiling cannot silently claim a qualified answer.
        self.assertNotEqual(self.work.current("invoice").value["status"], "ready")

    def test_settled_proposal_survives_failed_admission_without_another_call(self):
        provider = Provider()
        original_commit = self.journal.commit
        failed = []

        def fail_admission(branch, event_id, **kwargs):
            if event_id.endswith("/admit") and not failed:
                failed.append(event_id)
                raise sqlite3.OperationalError("injected admission write failure")
            return original_commit(branch, event_id, **kwargs)

        self.journal.commit = fail_admission
        try:
            with self.assertRaises(sqlite3.OperationalError):
                self.work.answer("invoice", provider)
        finally:
            self.journal.commit = original_commit
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)
        self.assertIsNotNone(self.work.pending("invoice"))
        # Reopen the process and provide no provider at all. The paid raw
        # observation, not an in-memory fallback, must be sufficient to finish.
        resumed = W.Work(Journal(self.path, self.registry), "live")
        self.assert_total(resumed.answer("invoice"), "29/2")
        self.assertIsNone(resumed.pending("invoice"))
        self.assertEqual(provider.calls, 1)

    def test_settlement_race_preserves_exact_outcome_for_provider_free_recovery(self):
        raw_program = json.dumps(PROGRAM, indent=2) + "\n\n"
        provider = Provider(raw_program, cost=5)
        original_settle = self.work.bridge.actuator.settle
        raced = []

        def race_settlement(*args, **kwargs):
            if not raced:
                raced.append(True)
                self.update({"unrelated/concurrent-writer": "committed"})
            # This receives the old expected_head from Bridge and encounters a
            # real compare-and-swap conflict against the concurrent event.
            return original_settle(*args, **kwargs)

        self.work.bridge.actuator.settle = race_settlement
        try:
            with self.assertRaises(I.SettlementPending) as caught:
                self.work.answer("invoice", provider)
        finally:
            self.work.bridge.actuator.settle = original_settle
        recovery = caught.exception.recovery
        self.assertIsInstance(caught.exception.__cause__, Conflict)
        self.assertEqual(recovery["observation"], {
            "evidence_id": "fixture-observation:1", "answer_key": "fixture-program",
            "answer": raw_program, "consumed_cost": 5, "status": "ok"})
        self.assertEqual(recovery["actual_cost"], 5)
        self.assertEqual(self.resources()["spent"], 0)
        self.assertEqual(self.resources()["held"], provider.max_cost)
        self.work.bridge.settle(**recovery)
        self.assert_total(self.work.answer("invoice"), "29/2")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 5)
        self.assertEqual(self.resources()["held"], 0)
        self.assertIsNone(self.work.pending("invoice"))

    def test_canceled_prepared_attempt_clears_pending_on_restart(self):
        provider = Provider()
        pending = self.work._start("invoice", provider)
        attempt = pending["attempt"]
        self.work.bridge.prepare(attempt + "/prepare", attempt, attempt)
        self.assertEqual(self.resources()["held"], provider.max_cost)
        self.work.bridge.cancel(attempt + "/cancel", attempt, reason="explicit cancellation before dispatch")
        self.assertIsNotNone(self.work.pending("invoice"))
        resumed = W.Work(Journal(self.path, self.registry), "live")
        result = resumed.answer("invoice", max_proposals=0)
        self.assertEqual(result.value["status"], "needs_model")
        self.assertIsNone(resumed.pending("invoice"))
        self.assertEqual(provider.calls, 0)
        self.assertEqual(self.resources()["spent"], 0)
        self.assertEqual(self.resources()["held"], 0)

    def test_second_driver_cannot_duplicate_an_inflight_provider_invocation(self):
        attempts = []

        def interleave(_):
            other = W.Work(Journal(self.path, self.registry), "live")
            try:
                other.answer("invoice", provider)
            except W.ProviderPending as exc:
                attempts.append(exc.attempt)
            else:
                self.fail("a second driver failed to report the outstanding invocation")

        provider = Provider(hook=interleave)
        self.assert_total(self.work.answer("invoice", provider), "29/2")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)

    def test_simultaneous_dispatch_claims_have_one_physical_provider_call(self):
        provider = Provider()
        pending = self.work._start("invoice", provider)
        attempt = pending["attempt"]
        self.work.bridge.prepare(attempt + "/prepare", attempt, attempt)
        work_items = [W.Work(Journal(self.path, self.registry), "live") for _ in range(2)]
        barrier = threading.Barrier(2)
        for work in work_items:
            original_claim = work.bridge.claim
            def synchronized_claim(*args, _claim=original_claim, **kwargs):
                barrier.wait(timeout=10)
                return _claim(*args, **kwargs)
            work.bridge.claim = synchronized_claim

        def answer(work):
            try:
                return work.answer("invoice", provider)
            except (Refused, Conflict, W.ProviderPending) as exc:
                return exc

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(answer, work_items))
        successes = [result for result in results if isinstance(result, R.Receipt)]
        self.assertEqual(len(successes), 1, results)
        self.assert_total(successes[0], "29/2")
        self.assertEqual(provider.calls, 1)
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(self.resources()["held"], 0)

    def test_source_change_during_provider_call_does_not_promote_old_request(self):
        provider = Provider(hook=lambda _: self.update({"facts/quantity": 8}))
        result = self.work.answer("invoice", provider)
        self.assertNotEqual(result.value["status"], "ready")
        self.assertEqual(self.resources()["spent"], 3)
        self.assertEqual(provider.calls, 1)
        self.assertIsNone(self.work.current("invoice").value.get("answer"))

    def test_revocation_during_provider_call_charges_work_but_prevents_publication(self):
        provider = Provider(hook=lambda _: self.update({"permit": False}))
        result = self.work.answer("invoice", provider)
        self.assertEqual(result.value["status"], "blocked")
        self.assertIsNone(result.value.get("answer"))
        self.assertEqual(self.resources()["spent"], 3)
        with self.assertRaises((Refused, R.ContractError, ValueError)):
            self.work.publish("inflight-revoked", "invoice")


if __name__ == "__main__":
    unittest.main()
