"""Structural search must preserve the residual interpreter's demand order.

The oracle evaluates the original program at every point.  These tests permit
an explicit residual fallback: an optimization may decline a program, but must
not turn a skipped source or numeric uncertainty into a required factor row.
"""
from copy import deepcopy
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import incremental_journal as J
import incremental_policy as P
import incremental_runtime as R
import residual_bounds as B
import residual_search as S
import residual_specialization as Z


def exact(value):
    return Fraction(*value) if isinstance(value, list) else Fraction(value)


def point_oracle(program, factors, facts):
    """Enumerate original expressions without compiler or factor-table helpers."""
    names = sorted(factors)
    width = len(str(math.prod(len(factors[name]) for name in names) - 1))
    rows, observed = [], set()

    def read(key):
        observed.add(key)
        return facts[key]

    for ordinal, indices in enumerate(itertools.product(*(range(len(factors[name])) for name in names))):
        box = {name: [index, index + 1] for name, index in zip(names, indices)}
        outcome = B.point_outcome(program, factors, box, read)
        rows.append({"id": "c" + str(ordinal).zfill(width),
                     "assignment": {name: factors[name][index] for name, index in zip(names, indices)},
                     "result": outcome})
    return rows, observed


def dependencies(certificate):
    """Actual tracked receipts, not mentions of a source in an expression AST."""
    result = set()

    def visit(value):
        if isinstance(value, dict):
            if value.get("schema") == R.RECEIPT_SCHEMA:
                result.update(dep["key"] for dep in value["dependencies"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(certificate)
    return result


def result_view(certificate):
    def public_row(row):
        return None if row is None else {
            "id": row["id"], "assignment": row.get("assignment", row.get("candidate")),
            "result": row["result"]}

    if certificate["mode"] == "specialized":
        return {"complete": certificate["complete"], "selected": public_row(certificate["selected"]),
                "frontier": [public_row(row) for row in certificate["frontier"]],
                "infeasible": certificate["claim"]["finite_domain_infeasible_established"]}
    residual = certificate["residual"]
    rows = {row["id"]: row for row in residual["rows"]}
    selected = None if residual["selected"] is None else rows[residual["selected"]]
    return {"complete": residual["frontier_complete"], "selected": public_row(selected),
            "frontier": [public_row(rows[name]) for name in residual["frontier"]],
            "infeasible": residual["finite_domain_infeasible_established"]}


def reseal_guard(certificate):
    """Rebind forged envelopes so rejection requires semantic guard checking."""
    guard, root = certificate["source_guard"], certificate["root"]
    evidence_fields = ("node_id", "value", "definition", "definition_stamp", "dependencies")
    guard["evidence_identity"] = P.digest({key: guard[key] for key in evidence_fields})
    for dependency in root["dependencies"]:
        if dependency["key"] == guard["node_id"]:
            dependency["support_identity"] = guard["evidence_identity"]
            dependency["observed_identity"] = (guard["evidence_identity"] if dependency["observe"] == "evidence"
                                               else R.canonical({"present": True, "value": guard["value"]}))
    root["evidence_identity"] = P.digest({key: root[key] for key in evidence_fields})
    certificate["certificate_sha256"] = P.digest(
        {key: value for key, value in certificate.items() if key != "certificate_sha256"})
    return certificate


class StructuralShortCircuitTests(unittest.TestCase):
    factors = {"x": [0, 1]}

    def make(self, program, facts=None, factors=None):
        registry = S.register(R.Registry())
        search = S.ResidualSearch(R.Runtime(facts or {}, {}, registry))
        search.configure(S.Problem("short-circuit", factors or self.factors, {"cost": "min"}, program=program))
        return Z.SpecializedSearch(search)

    def assert_cold(self, view, certificate):
        if certificate["mode"] == "specialized":
            self.assertTrue(Z.verify_certificate(certificate)["verified"])
            self.assertTrue(view.audit_cold(certificate)["verified"])
        else:
            self.assertTrue(S.verify_certificate(certificate["residual"])["verified"])
            self.assertTrue(view.search.audit_cold(certificate["residual"])["verified"])
        cold = Z.SpecializedSearch(S.ResidualSearch(view.runtime.cold_runtime(), view.search.namespace))
        self.assertEqual(cold.solve(), certificate)

    def assert_known_oracle(self, view, program, facts, *, factors=None, skipped=()):
        rows, observed = point_oracle(program, factors or self.factors, facts)
        self.assertTrue(all(row["result"]["status"] != "unknown" for row in rows))
        for name in skipped:
            self.assertNotIn(name, observed)
        certificate = view.advance(128)
        actual = result_view(certificate)
        self.assertTrue(actual["complete"])
        eligible = [row for row in rows if row["result"]["status"] == "eligible"]
        expected = min(eligible, key=lambda row: (exact(row["result"]["metrics"]["cost"]), row["id"]), default=None)
        self.assertEqual(actual["infeasible"], expected is None)
        if expected is None:
            self.assertIsNone(actual["selected"])
            self.assertEqual(actual["frontier"], [])
        else:
            self.assertEqual(actual["selected"]["id"], expected["id"])
            self.assertEqual(actual["selected"]["result"]["metrics"], expected["result"]["metrics"])
            self.assertEqual({exact(row["result"]["metrics"]["cost"]) for row in actual["frontier"]},
                             {exact(expected["result"]["metrics"]["cost"])})
        for name in skipped:
            self.assertNotIn(name, dependencies(certificate))
        self.assert_cold(view, certificate)
        return certificate

    def test_true_or_skips_missing_null_range_and_malformed_source(self):
        program = {"metrics": {"cost": ["var", "x"]},
                   "constraints": [["or", ["bool", True], ["le", ["read", "irrelevant"], ["lit", 0]]]]}
        for facts in ({}, {"irrelevant": None}, {"irrelevant": {"range": [-2, 2]}},
                      {"irrelevant": {"not": "numeric"}}):
            with self.subTest(facts=facts):
                self.assert_known_oracle(self.make(program, facts), program, facts, skipped=("irrelevant",))

    def test_false_and_skips_missing_and_malformed_source(self):
        program = {"metrics": {"cost": ["var", "x"]},
                   "constraints": [["and", ["bool", False], ["le", ["read", "irrelevant"], ["lit", 0]]]]}
        for facts in ({}, {"irrelevant": {"not": "numeric"}}):
            with self.subTest(facts=facts):
                self.assert_known_oracle(self.make(program, facts), program, facts, skipped=("irrelevant",))

    def test_false_first_constraint_skips_later_constraints_and_metrics(self):
        for first in (["bool", False], ["le", ["read", "gate"], ["lit", 0]]):
            program = {"metrics": {"cost": ["read", "metric_poison"]},
                       "constraints": [first, ["le", ["read", "constraint_poison"], ["lit", 0]]]}
            for extra in ({}, {"metric_poison": {"bad": 1}, "constraint_poison": {"bad": 2}}):
                facts = {"gate": 1, **extra}
                with self.subTest(first=first, facts=facts):
                    self.assert_known_oracle(self.make(program, facts), program, facts,
                                             skipped=("metric_poison", "constraint_poison"))

    def test_nested_negation_keeps_ordered_short_circuit(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["not", ["and", ["not", ["le", ["read", "gate"], ["lit", 0]]],
                     ["or", ["eq", ["read", "irrelevant"], ["lit", 3]], ["bool", None]]]],
            ["or", ["and", ["bool", None], ["bool", False]], ["bool", True],
             ["lt", ["read", "second_poison"], ["lit", 1]]]]}
        facts = {"gate": 0, "irrelevant": {"bad": 1}, "second_poison": {"bad": 2}}
        self.assert_known_oracle(self.make(program, facts), program, facts,
                                 skipped=("irrelevant", "second_poison"))

    def test_skipped_source_free_numeric_uncertainty_is_not_required(self):
        uncertain = ["if", ["bool", None], ["lit", 0], ["lit", 2]]
        uncertain_predicate = ["le", uncertain, ["lit", 1]]
        for predicate in (["or", ["bool", True], uncertain_predicate],
                          ["or", uncertain_predicate, ["bool", True]],
                          ["and", ["bool", False], uncertain_predicate],
                          ["and", uncertain_predicate, ["bool", False]]):
            program = {"metrics": {"cost": ["var", "x"]}, "constraints": [predicate]}
            with self.subTest(predicate=predicate):
                self.assert_known_oracle(self.make(program), program, {})

    def test_interval_constraint_truth_does_not_require_exact_hidden_value(self):
        for expression, facts in ((["read", "interval"], {"interval": {"range": [0, 2]}}),
                                  (["if", ["bool", None], ["lit", 0], ["lit", 2]], {})):
            for limit in (2, -1):
                program = {"metrics": {"cost": ["var", "x"]},
                           "constraints": [["le", expression, ["lit", limit]]]}
                with self.subTest(expression=expression, limit=limit):
                    self.assert_known_oracle(self.make(program, facts), program, facts)

    def test_decisive_later_literal_does_not_erase_an_observed_prefix(self):
        for op, decisive in (("or", True), ("and", False)):
            program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
                [op, ["le", ["read", "needed"], ["lit", 0]], ["bool", decisive]]]}
            with self.subTest(op=op):
                facts = {"needed": {"not": "numeric"}}
                with self.assertRaises(ValueError):
                    point_oracle(program, self.factors, facts)
                with self.assertRaises(ValueError):
                    self.make(program, facts).advance(128)
                view = self.make(program)
                certificate = self.assert_known_oracle(view, program, {})
                self.assertIn("needed", dependencies(certificate))
                view.search.update_sources(facts)
                with self.assertRaises(ValueError):
                    view.solve()

    def test_inactive_source_edits_reuse_until_gate_changes(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["le", ["read", "gate"], ["lit", 0]],
             ["le", ["read", "later"], ["lit", 0]]]]}
        facts = {"gate": 0}
        view = self.make(program, facts)
        old = self.assert_known_oracle(view, program, facts, skipped=("later",))
        facts["later"] = {"bad": "still unobserved"}
        view.search.update_sources({"later": facts["later"]})
        view.runtime.reset_stats()
        reused = view.solve()
        # Qualification may check whether an edited source became a strict
        # numeric fact. It must not re-execute the unaffected residual cut or
        # evaluate eager factors while the original branch remains skipped.
        calls = view.runtime.stats["by_node"]
        self.assertFalse(any(key.startswith(view.search.namespace + "/") for key in calls))
        work = view.runtime.stats["operator_work"]
        self.assertEqual(work.get("residual.factor_rows", 0), 0)
        self.assertEqual(work.get("factor_pair_visits", 0), 0)
        self.assertEqual(result_view(reused), result_view(old))
        self.assertNotIn("later", dependencies(reused))
        self.assert_cold(view, reused)
        with self.assertRaises(ValueError):
            view.validate_current(old)

        facts["gate"] = 1
        view.search.update_sources({"gate": 1})
        with self.assertRaises(ValueError):
            point_oracle(program, self.factors, facts)
        with self.assertRaises(ValueError):
            view.solve()
        del facts["later"]
        view.search.update_sources(remove=["later"])
        missing = view.advance(128)
        self.assertTrue(all(row["result"]["status"] == "unknown"
                            for row in point_oracle(program, self.factors, facts)[0]))
        self.assertFalse(result_view(missing)["complete"])
        self.assertFalse(result_view(missing)["infeasible"])
        self.assertIn("later", dependencies(missing))
        self.assert_cold(view, missing)

        facts["later"] = -1
        view.search.update_sources({"later": -1})
        self.assert_known_oracle(view, program, facts)
        facts["later"] = 1
        view.search.update_sources({"later": 1})
        self.assert_known_oracle(view, program, facts)

    def test_needed_source_missing_or_malformed_is_not_silently_suppressed(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["bool", False], ["le", ["read", "needed"], ["lit", 0]]]]}
        view = self.make(program)
        missing = view.advance(128)
        self.assertFalse(result_view(missing)["complete"])
        self.assertFalse(result_view(missing)["infeasible"])
        self.assertIsNone(result_view(missing)["selected"])
        self.assertIn("needed", dependencies(missing))
        self.assert_cold(view, missing)
        view.search.update_sources({"needed": {"bad": 1}})
        with self.assertRaises(ValueError):
            view.solve()

    def test_skipped_computed_source_is_never_invoked_even_after_fact_replacement(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["le", ["read", "gate"], ["lit", 0]],
             ["le", ["read", "later"], ["lit", 0]]]]}
        calls = []

        def forbidden(reader, parameters):
            calls.append("invoked")
            raise AssertionError("source callback invoked")

        registry = S.register(R.Registry()).register("test.short-circuit-bomb", "1", forbidden)
        definition = R.Definition("test.short-circuit-bomb", "1")
        runtime = R.Runtime({"gate": 0}, {"later": definition}, registry)
        search = S.ResidualSearch(runtime)
        search.configure(S.Problem("short-circuit", self.factors, {"cost": "min"}, program=program))
        view = Z.SpecializedSearch(search)
        first = self.assert_known_oracle(view, program, {"gate": 0}, skipped=("later",))
        self.assertEqual(first["mode"], "residual")
        self.assertEqual(calls, [])

        runtime.update({"later": 7}, remove_definitions=["later"])
        eager = self.assert_known_oracle(view, program, {"gate": 0, "later": 7})
        self.assertEqual(eager["mode"], "specialized")
        runtime.update(remove=["later"], definitions={"later": definition})
        restored = self.assert_known_oracle(view, program, {"gate": 0}, skipped=("later",))
        self.assertEqual(restored["mode"], "residual")
        self.assertEqual(calls, [])
        with self.assertRaises(ValueError):
            view.validate_current(eager)

        runtime.update({"gate": 1})
        with self.assertRaisesRegex(AssertionError, "source callback invoked"):
            view.solve()
        self.assertEqual(calls, ["invoked"])

    def test_resealed_guard_forgery_cannot_authorize_eager_materialization(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["le", ["read", "gate"], ["lit", 0]],
             ["le", ["read", "later"], ["lit", 0]]]]}
        view = self.make(program, {"gate": 0, "later": 3})
        good = view.solve()
        self.assertEqual(good["mode"], "specialized")
        self.assertTrue(Z.verify_certificate(good)["verified"])

        for mutation in ("disqualified", "missing-observation", "uncertain-source", "not-a-base-fact",
                         "wrong-definition", "contradictory-source"):
            forged = deepcopy(good)
            guard = forged["source_guard"]
            if mutation == "disqualified":
                guard["value"] = {"qualified": False, "reason": "source-not-direct-fact:later"}
            elif mutation == "missing-observation":
                guard["dependencies"] = [dep for dep in guard["dependencies"]
                                         if not (dep["kind"] == "read" and dep["key"] == "later")]
            elif mutation in ("uncertain-source", "contradictory-source"):
                source = next(dep for dep in guard["dependencies"] if dep["kind"] == "read" and dep["key"] == "later")
                source["observed_identity"] = R.canonical({"present": True, "value":
                    {"range": [0, 1]} if mutation == "uncertain-source" else -3})
                source["support_identity"] = "e" * 64
            elif mutation == "not-a-base-fact":
                membership = next(dep for dep in guard["dependencies"] if dep["kind"] == "keys")
                membership["observed_identity"] = R.canonical(
                    [key for key in json.loads(membership["observed_identity"]) if key != "later"])
                membership["support_identity"] = "e" * 64
                # This is exactly the short qualification trace for a computed
                # source; retaining qualified=True must still be rejected.
                guard["dependencies"] = [dep for dep in guard["dependencies"]
                                         if dep["kind"] != "read" or dep["key"] == view.plan_key]
            else:
                guard["definition"] = R.Definition("test.forged-source-qualification", "1").identity
            with self.subTest(mutation=mutation), self.assertRaises((ValueError, R.ContractError)):
                Z.verify_certificate(reseal_guard(forged))

    def test_supplied_qualification_fact_cannot_replace_the_guard_program(self):
        program = {"metrics": {"cost": ["var", "x"]},
                   "constraints": [["le", ["read", "limit"], ["lit", 2]]]}
        view = self.make(program, {"limit": 1})
        self.assertEqual(view.solve()["mode"], "specialized")
        view.runtime.update({view.source_guard_key: {"qualified": True, "reason": None}},
                            remove_definitions=[view.source_guard_key])
        # Direct demands must reject the replacement too: the facade's own
        # definition check cannot protect clients of the compiled root node.
        for runtime in (view.runtime, view.runtime.cold_runtime()):
            with self.subTest(cold=runtime is not view.runtime), self.assertRaisesRegex(
                    ValueError, "total-source qualification"):
                runtime.demand(view.root_key)
        with self.assertRaisesRegex(ValueError, "qualification replaced"):
            view.solve()

    def test_concurrent_update_after_source_qualification_cannot_mix_certificate_cuts(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["le", ["read", "gate"], ["lit", 0]],
             ["le", ["read", "later"], ["lit", 0]]]]}
        for facts, mode in (({"gate": 0, "later": 3}, "specialized"), ({"gate": 0}, "residual")):
            with self.subTest(mode=mode):
                view = self.make(program, facts)
                before = self.assert_known_oracle(view, program, facts)
                self.assertEqual(before["mode"], mode)
                strategy = view._strategy

                def concurrent_change(settings):
                    result = strategy(settings)
                    view.search.update_sources({"unrelated_concurrent_edit": 1})
                    return result

                with patch.object(view, "_strategy", side_effect=concurrent_change):
                    with self.assertRaisesRegex(ValueError, "crossed runtime revisions"):
                        view.solve()
                # The edit is an ordinary valid revision; a fresh solve must
                # produce a coherent certificate rather than poison the view.
                after = self.assert_known_oracle(view, program, facts)
                self.assertEqual(result_view(after), result_view(before))

    def test_additive_source_free_and_strict_shared_metric_remain_specialized(self):
        factors = {"x": [0, 1, 2], "y": [0, 1]}
        cost = ["add", ["var", "x"], ["var", "y"]]
        programs = [({"metrics": {"cost": cost}, "constraints": [["le", cost, ["lit", 2]]]}, {}),
                    ({"metrics": {"cost": ["read", "price"]},
                      "constraints": [["le", ["read", "price"], ["lit", 5]]]}, {"price": 3})]
        for program, facts in programs:
            with self.subTest(program=program):
                view = self.make(program, facts, factors)
                certificate = self.assert_known_oracle(view, program, facts, factors=factors)
                self.assertEqual(certificate["mode"], "specialized")

    def test_journal_restart_preserves_lazy_evidence_and_gate_reactivation(self):
        program = {"metrics": {"cost": ["var", "x"]}, "constraints": [
            ["or", ["le", ["read", "gate"], ["lit", 0]],
             ["le", ["read", "later"], ["lit", 0]]]]}
        facts = {"gate": 0, "later": {"bad": "unobserved"}}
        registry = S.register(R.Registry())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short-circuit.db"
            journal = J.Journal(path, registry)
            journal.create("main", "initial", R.Runtime(facts, {}, registry))
            search = S.ResidualSearch.durable(journal, "main")
            search.configure(S.Problem("short-circuit", self.factors, {"cost": "min"}, program=program))
            view = Z.SpecializedSearch(search)
            first = self.assert_known_oracle(view, program, facts, skipped=("later",))

            restarted = J.Journal(path, registry)
            restored = Z.SpecializedSearch(S.ResidualSearch.durable(restarted, "main"))
            self.assertEqual(restored.solve(), first)
            restored.search.update_sources({"gate": 1, "later": -2})
            current = self.assert_known_oracle(restored, program, {"gate": 1, "later": -2})
            self.assertIn("later", dependencies(current))
            reopened = Z.SpecializedSearch(S.ResidualSearch.durable(J.Journal(path, registry), "main"))
            self.assertEqual(reopened.solve(), current)
            self.assertEqual(restarted.replay("main").snapshot_sha256, restored.runtime.snapshot_sha256)
            self.assertTrue(restarted.audit_storage()["verified"])


if __name__ == "__main__":
    unittest.main()
