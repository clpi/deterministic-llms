"""Independent adversarial controls for retained executable-work obligations.

These are deterministic protocol controls. They test regression-preserving
repair across frozen source cuts, not neural proposal quality or universal
program correctness. The independent invoice oracle is imperative Fraction
arithmetic and does not execute the proposed expression program.
"""
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import executable_work as W
import incremental_runtime as R
from incremental_journal import Journal
from reactive_execution import Refused
from test_executable_work import PROGRAM, Provider, invoice_checker, number


def constant(value):
    value = Fraction(value)
    encoded = value.numerator if value.denominator == 1 else [value.numerator, value.denominator]
    return {"metrics": {"total": ["lit", encoded]}, "constraints": []}


def plus_fee(amount):
    return {"metrics": {"total": ["add", PROGRAM["metrics"]["total"], ["lit", amount]]},
            "constraints": []}


def contextual_checker(reader, inputs, metrics, parameters):
    if reader.get("private/checker_available") is False:
        raise ValueError("trusted checker unavailable")
    base = (number(reader.get(inputs["quantity"])) * number(reader.get(inputs["unit_price"]))
            + number(reader.get(inputs["shipping"])))
    fee = parameters.get("fee", 0) + reader.get("private/fee")
    return {"accepted": number(metrics["total"]) == base + fee,
            "reason": parameters.get("secret", "separate imperative context check")}


class Fixture:
    def __init__(self, path, *, retain=True, capacity=128, checker=invoice_checker,
                 parameters=None, optional_input=False, configure_registry=None):
        self.path = path
        self.retain, self.capacity = retain, capacity
        self.registry = W.install(R.Registry())
        W.register_checker(self.registry, "test.learning-checker", "1", checker)
        if configure_registry is not None:
            configure_registry(self.registry)
        self.journal = Journal(path, self.registry)
        self.journal.create("live", "genesis", R.Runtime({
            "facts/quantity": 3, "facts/unit_price": [7, 2], "facts/shipping": 4,
            "private/fee": 0, "private/checker_available": True, "permit": True,
        }, {}, self.registry, scope="learning-controls"))
        self.work = W.Work(self.journal, "live", retain_counterexamples=retain, max_cases=capacity)
        self.work.bridge.actuator.configure("resources", {"tokens": 10000})
        self.contract = {
            "intent": "Compute quantity times unit price plus shipping using exact arithmetic.",
            "inputs": {"quantity": "facts/quantity", "unit_price": "facts/unit_price",
                       "shipping": "facts/shipping"},
            "outputs": ["total"],
            "checker": {"op": "test.learning-checker", "version": "1", "params": parameters or {}},
            "guards": ["permit"],
        }
        if optional_input:
            self.contract["inputs"]["coupon"] = "facts/coupon"
        self.work.configure("configure", "invoice", self.contract)
        self.sequence = 0

    def update(self, changes=None, *, remove=()):
        self.sequence += 1
        self.journal.commit("live", "update:" + str(self.sequence),
                            expected_head=self.journal.head("live").event_id,
                            updates=changes, remove=remove)

    def learning(self):
        return self.work.learning("invoice")

    def resources(self):
        return self.work.bridge.actuator.status()["resources"]["tokens"]

    def restart(self):
        self.journal = Journal(self.path, self.registry)
        self.work = W.Work(self.journal, "live", retain_counterexamples=self.retain,
                           max_cases=self.capacity)


class ExecutableLearningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="prlm-learning-test-")
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def fixture(self, name="main", **kwargs):
        return Fixture(self.root / (name + ".sqlite"), **kwargs)

    def assert_total(self, receipt, expected):
        self.assertEqual(receipt.value["status"], "ready", receipt.value)
        self.assertEqual(number(receipt.value["answer"]["total"]), Fraction(expected))

    def test_current_only_repair_demonstrates_an_actual_regression(self):
        f = self.fixture(retain=False)
        provider = Provider(constant("29/2"), constant("43/2"))
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        f.update({"facts/quantity": 3})
        self.assertEqual(f.work.current("invoice").value["status"], "needs_model")
        self.assertEqual(provider.calls, 2)
        self.assertEqual(f.learning()["cases"], [])
        self.assertEqual(f.learning()["rejected"], {})

    def test_retained_cut_rejects_current_only_repair_then_accepts_general_program(self):
        f = self.fixture()
        provider = Provider(constant("29/2"), constant("43/2"), PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        bad_repair = f.work.answer("invoice", provider)
        self.assertEqual(bad_repair.value["status"], "needs_model")
        self.assertEqual(provider.calls, 2)
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        f.update({"facts/quantity": 3})
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        self.assertEqual(provider.calls, 3)
        self.assertEqual(f.resources()["spent"], 9)
        self.assertEqual(f.resources()["held"], 0)
        self.assertGreaterEqual(len(f.learning()["cases"]), 2)

    def _assert_staged_checker_dependency_refused(self, *, derived):
        active_key = W._key("work", "active", "invoice")
        observed_key = "private/active-present"

        def checker(reader, inputs, metrics, parameters):
            verdict = invoice_checker(reader, inputs, metrics, parameters)
            present = reader.get(observed_key) if derived else reader.exists(active_key)
            return {"accepted": verdict["accepted"] and present,
                    "reason": "requires active binding in the checked source cut"}

        def register(registry):
            registry.register("test.learning-active-present", "1",
                              lambda reader, params: reader.exists(active_key))

        f = self.fixture(checker=checker, configure_registry=register)
        if derived:
            f.journal.commit("live", "derived-active-presence",
                             expected_head=f.journal.head("live").event_id,
                             definitions={observed_key: R.Definition("test.learning-active-present", "1")})
        before = f.learning()
        provider = Provider(PROGRAM)
        with self.assertRaises(Refused):
            f.work.answer("invoice", provider)
        self.assertEqual(f.learning(), before)
        self.assertEqual(f.work.current("invoice").value["status"], "needs_model")
        self.assertIsNotNone(f.work.pending("invoice"))
        self.assertEqual((provider.calls, f.resources()["spent"], f.resources()["held"]), (1, 3, 0))
        f.restart()
        with self.assertRaises(Refused):
            f.work.answer("invoice", provider)
        self.assertEqual(provider.calls, 1, "retry must preserve the settled observation")
        self.assertEqual(f.learning(), before, "unreproducible cuts must not become refutations")

    def test_staged_only_direct_checker_dependency_cannot_poison_learning(self):
        self._assert_staged_checker_dependency_refused(derived=False)

    def test_staged_only_transitive_checker_dependency_cannot_poison_learning(self):
        self._assert_staged_checker_dependency_refused(derived=True)

    def test_stable_owned_resource_checker_dependency_remains_supported(self):
        resource_key = W._key("execution", "configuration", "")

        def checker(reader, inputs, metrics, parameters):
            verdict = invoice_checker(reader, inputs, metrics, parameters)
            capacity = reader.get(resource_key, observe="evidence")["capacities"]["tokens"]
            return {"accepted": verdict["accepted"] and capacity > 0,
                    "reason": "exact invoice under the configured resource policy"}

        f = self.fixture(checker=checker)
        provider = Provider(constant("29/2"), PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 2)
        self.assertGreaterEqual(len(f.learning()["cases"]), 2)

    def test_later_successful_observations_are_also_regression_obligations(self):
        f = self.fixture()
        initial = {"metrics": {"total": ["if", ["eq", ["read", "quantity"], ["lit", 7]],
                                        ["lit", [57, 2]], ["lit", [29, 2]]]}, "constraints": []}
        # This repair fits the initial and latest cuts but regresses the observed q=7 cut.
        regress_middle = {"metrics": {"total": ["if", ["eq", ["read", "quantity"], ["lit", 3]],
                                               ["lit", [29, 2]], ["lit", [43, 2]]]}, "constraints": []}
        provider = Provider(initial, regress_middle, PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 7})
        self.assert_total(f.work.answer("invoice", provider), "57/2")
        f.update({"facts/quantity": 5})
        self.assertEqual(f.work.answer("invoice", provider).value["status"], "needs_model")
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 3)

    def test_observe_is_idempotent_and_returned_learning_is_defensive(self):
        f = self.fixture()
        self.assert_total(f.work.answer("invoice", Provider()), "29/2")
        before = f.learning()
        for _ in range(4):
            f.work.observe("invoice")
        self.assertEqual(f.learning(), before)
        mutable = f.learning()
        mutable["cases"].clear()
        mutable["rejected"]["forged"] = "forged"
        self.assertEqual(f.learning(), before)

    def test_published_intermediate_answer_becomes_a_regression_obligation(self):
        f = self.fixture()
        initial = {"metrics": {"total": ["if", ["eq", ["read", "quantity"], ["lit", 7]],
                                        ["lit", [57, 2]], ["lit", [29, 2]]]}, "constraints": []}
        regress_published = {"metrics": {"total": ["if", ["eq", ["read", "quantity"], ["lit", 3]],
                                                  ["lit", [29, 2]], ["lit", [43, 2]]]}, "constraints": []}
        provider = Provider(initial, regress_published, PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 7})
        self.assert_total(f.work.current("invoice"), "57/2")
        f.work.publish("published-intermediate", "invoice")
        f.update({"facts/quantity": 5})
        self.assertEqual(f.work.answer("invoice", provider).value["status"], "needs_model")
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 3)

    def test_missing_inputs_and_revoked_authority_do_not_create_counterexamples(self):
        f = self.fixture()
        self.assert_total(f.work.answer("invoice", Provider()), "29/2")
        before = f.learning()
        f.update(remove=["facts/unit_price"])
        self.assertEqual(f.work.current("invoice").value["status"], "unknown")
        f.work.observe("invoice")
        self.assertEqual(f.learning(), before)
        f.update({"facts/unit_price": [7, 2], "permit": False})
        self.assertEqual(f.work.current("invoice").value["status"], "blocked")
        f.work.observe("invoice")
        self.assertEqual(f.learning(), before)

    def test_restart_preserves_the_obligations_that_reject_a_regressive_repair(self):
        f = self.fixture()
        provider = Provider(constant("29/2"), constant("43/2"), PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        f.work.observe("invoice")
        before = f.learning()
        f.restart()
        self.assertEqual(f.learning(), before)
        self.assertEqual(f.work.answer("invoice", provider).value["status"], "needs_model")
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 3)
        self.assertEqual(f.resources()["spent"], 9)

    def test_refuted_program_cannot_reenter_when_an_earlier_input_returns(self):
        f = self.fixture()
        provider = Provider(constant("29/2"))
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        f.work.observe("invoice")
        refutations = R.clone(f.learning()["rejected"])
        self.assertTrue(refutations)
        f.update({"facts/quantity": 3})
        self.assertEqual(f.work.current("invoice").value["status"], "needs_model")
        self.assertEqual(f.work.answer("invoice", provider).value["status"], "needs_model")
        self.assertEqual(f.learning()["rejected"], refutations)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(f.resources()["spent"], 6)

    def test_historical_checker_context_is_loaded_from_the_frozen_cut(self):
        f = self.fixture(checker=contextual_checker)
        repair = {"metrics": {"total": ["if", ["eq", ["read", "quantity"], ["lit", 3]],
                                       PROGRAM["metrics"]["total"], plus_fee(3)["metrics"]["total"]]},
                  "constraints": []}
        provider = Provider(constant("29/2"), repair)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        original = f.learning()["cases"][0]
        f.update({"facts/quantity": 5, "private/fee": 3})
        self.assert_total(f.work.answer("invoice", provider), "49/2")
        frozen = f.journal.checkout_event(original["event_id"])
        self.assertEqual(frozen.snapshot_sha256, original["state_id"])
        self.assertEqual(frozen.demand("private/fee").value, 0)
        self.assertEqual(f.journal.checkout("live").demand("private/fee").value, 3)
        self.assertEqual(provider.calls, 2)

    def test_private_checker_parameters_never_enter_repair_feedback(self):
        sentinel = "sentinel-private-learning-context-74125"
        f = self.fixture(checker=contextual_checker, parameters={"secret": sentinel})
        provider = Provider(constant("29/2"), PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 2)
        for request in provider.requests:
            encoded = R.canonical(request)
            self.assertNotIn(sentinel, encoded)
            self.assertNotIn("private/fee", encoded)
            self.assertNotIn("test.learning-checker", encoded)
        self.assertTrue(provider.requests[-1].get("feedback"))

    def test_an_unknown_historical_execution_cannot_admit_or_fabricate_a_refutation(self):
        f = self.fixture(optional_input=True)
        coupon = ["read", "coupon"]
        unknown_before = {"metrics": {"total": ["sub", ["add", PROGRAM["metrics"]["total"], coupon], coupon]},
                          "constraints": []}
        provider = Provider(constant("29/2"), unknown_before, PROGRAM)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5, "facts/coupon": 9})
        f.work.observe("invoice")
        before = dict(f.learning()["rejected"])
        self.assertEqual(f.work.answer("invoice", provider).value["status"], "needs_model")
        self.assertEqual(f.learning()["rejected"], before)
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        self.assertEqual(provider.calls, 3)

    def test_contract_revision_isolates_obligations_and_restoration_recovers_them(self):
        f = self.fixture(checker=contextual_checker)
        provider = Provider(PROGRAM, plus_fee(9))
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        self.assert_total(f.work.answer("invoice", provider), "43/2")
        original_cases = R.clone(f.learning()["cases"])
        changed = R.clone(f.contract)
        changed["intent"] += " Add the new fixed fee of nine."
        changed["checker"]["params"] = {"fee": 9}
        f.work.configure("revised-contract", "invoice", changed)
        self.assertEqual(f.learning()["cases"], [])
        self.assert_total(f.work.answer("invoice", provider), "61/2")
        self.assertEqual(len(f.learning()["cases"]), 1)
        f.work.configure("restore-contract", "invoice", f.contract)
        self.assertEqual(f.learning()["cases"], original_cases)

    def test_corpus_capacity_refuses_without_forgetting_existing_obligations(self):
        f = self.fixture(capacity=1)
        provider = Provider()
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        before = f.learning()
        f.update({"facts/quantity": 5})
        with self.assertRaisesRegex(Refused, "capacity exhausted"):
            f.work.observe("invoice")
        self.assertEqual(f.learning(), before)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(f.resources()["spent"], 3)
        f.update({"permit": False})
        f.work.observe("invoice")
        self.assertEqual(f.learning(), before)

    def test_trusted_checker_exceptions_are_visible_and_do_not_change_learning(self):
        f = self.fixture(checker=contextual_checker)
        self.assert_total(f.work.answer("invoice", Provider()), "29/2")
        before = f.learning()
        f.update({"private/checker_available": False})
        with self.assertRaisesRegex(ValueError, "trusted checker unavailable"):
            f.work.observe("invoice")
        self.assertEqual(f.learning(), before)

    def test_capacity_failure_after_settlement_preserves_paid_observation_for_recovery(self):
        f = self.fixture(capacity=1)
        provider = Provider()
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        original_cases = R.clone(f.learning()["cases"])
        alternate = R.clone(f.contract)
        alternate["intent"] += " Use the separately declared alternate contract."
        f.work.configure("alternate-contract", "invoice", alternate)
        self.assert_total(f.work.answer("invoice", provider), "29/2")
        f.update({"facts/quantity": 5})
        f.work.configure("restore-full-contract", "invoice", f.contract)
        # The retained artifact belongs to the alternate contract, so observing
        # it cannot fill the original corpus before the newly paid proposal.
        with self.assertRaisesRegex(Refused, "capacity exhausted"):
            f.work.answer("invoice", provider)
        self.assertEqual(provider.calls, 3)
        self.assertEqual(f.resources()["spent"], 9)
        self.assertEqual(f.resources()["held"], 0)
        pending = R.clone(f.work.pending("invoice"))
        self.assertIsNotNone(pending)
        self.assertEqual(f.learning()["cases"], original_cases)
        f.restart()
        with self.assertRaisesRegex(Refused, "capacity exhausted"):
            f.work.answer("invoice", provider)
        self.assertEqual(f.work.pending("invoice"), pending)
        self.assertEqual(provider.calls, 3)
        self.assertEqual(f.resources()["spent"], 9)


if __name__ == "__main__":
    unittest.main()
