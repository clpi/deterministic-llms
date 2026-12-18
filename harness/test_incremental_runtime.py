"""Operational contracts for arbitrary tracked computations and exact reuse."""
from dataclasses import replace
import json
import random
import unittest

import incremental_runtime as I


def registry():
    return (I.Registry()
            .register("read", "1", lambda r, p: r.get(p["id"], p.get("default"),
                                                      observe=p.get("observe", "value")))
            .register("abs", "1", lambda r, p: abs(r.get(p)))
            .register("sum", "1", lambda r, p: sum(r.get(k, 0) for k in p))
            .register("branch", "1", lambda r, p: r.get(r.get(p["selector"])))
            .register("keys", "1", lambda r, p: r.keys(p))
            .register("scan", "1", lambda r, p: r.scan(p))
            .register("exists", "1", lambda r, p: r.exists(p))
            .register("top", "1", lambda r, p: sorted(r.scan(p).items(),
                                                       key=lambda x: (-x[1], x[0]))[0][0]
                      if r.keys(p) else None))


class RuntimeTests(unittest.TestCase):
    def test_lazy_dynamic_reads_and_branch_replacement(self):
        rt = I.Runtime({"selector": "left", "left": 7, "right": 11},
                       {"answer": I.Definition("branch", "1", {"selector": "selector"})}, registry())
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        first = rt.demand("answer")
        self.assertEqual(first.value, 7)
        self.assertEqual([d.key for d in first.dependencies], ["selector", "left"])
        rt.reset_stats()
        rt.update({"right": 13})
        self.assertEqual(rt.demand("answer").value, 7)
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        rt.update({"selector": "right"})
        self.assertEqual(rt.demand("answer").value, 13)
        rt.reset_stats()
        rt.update({"left": 99})
        self.assertEqual(rt.demand("answer").value, 13)
        self.assertEqual(rt.stats["evaluator_calls"], 0)

    def test_child_validates_before_parent_reuse(self):
        rt = I.Runtime({"x": 1}, {"a": I.Definition("read", "1", {"id": "x"}),
                                  "b": I.Definition("sum", "1", ["a", "a"])}, registry())
        self.assertEqual(rt.demand("b").value, 2)
        rt.update({"x": 3})
        self.assertEqual(rt.demand("b").value, 6)
        self.assertEqual(rt.demand("b").to_record(), rt.cold("b").to_record())

    def test_early_cutoff_preserves_value_and_refreshes_evidence_transitively(self):
        rt = I.Runtime({"x": -2}, {
            "abs": I.Definition("abs", "1", "x"),
            "value": I.Definition("read", "1", {"id": "abs"}),
            "authority": I.Definition("read", "1", {"id": "value", "observe": "evidence"})}, registry())
        before = rt.demand("authority")
        rt.reset_stats()
        rt.update({"x": 2})
        after = rt.demand("authority")
        self.assertEqual(after.value, before.value)
        self.assertNotEqual(after.evidence_identity, before.evidence_identity)
        self.assertEqual(rt.stats["by_node"], {"abs": 1, "authority": 1})
        self.assertEqual(rt.stats["early_cutoffs"], 1)
        self.assertEqual(after.to_record(), rt.cold("authority").to_record())

    def test_equal_source_reassertion_changes_support_without_value_recompute(self):
        rt = I.Runtime({"x": 2}, {"a": I.Definition("read", "1", {"id": "x"}),
                                  "b": I.Definition("read", "1", {"id": "a"})}, registry())
        old = rt.demand("b")
        rt.reset_stats()
        rt.update({"x": 2})
        new = rt.demand("b")
        self.assertEqual(new.value, old.value)
        self.assertNotEqual(new.evidence_identity, old.evidence_identity)
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        self.assertEqual(rt.stats["early_cutoffs"], 2)
        self.assertEqual(new.to_record(), rt.cold("b").to_record())

    def test_missing_get_tracks_insertion_and_deletion(self):
        rt = I.Runtime({}, {"a": I.Definition("read", "1", {"id": "missing", "default": 8})}, registry())
        self.assertEqual(rt.demand("a").value, 8)
        rt.update({"missing": 9})
        self.assertEqual(rt.demand("a").value, 9)
        rt.update(remove=("missing",))
        self.assertEqual(rt.demand("a").value, 8)

    def test_absence_aba_has_new_evidence(self):
        rt = I.Runtime({}, {"a": I.Definition("exists", "1", "x")}, registry())
        first = rt.demand("a")
        rt.update({"x": 5})
        rt.update(remove=("x",))
        self.assertFalse(rt.demand("a").value)
        self.assertNotEqual(rt.demand("a").evidence_identity, first.evidence_identity)
        self.assertEqual(rt.demand("a").to_record(), rt.cold("a").to_record())

    def test_exists_observes_presence_without_evaluating_definition(self):
        reg = registry().register("fail", "1", lambda r, p: 1 / 0)
        rt = I.Runtime({}, {"bad": I.Definition("fail", "1"),
                            "exists": I.Definition("exists", "1", "bad")}, reg)
        self.assertTrue(rt.demand("exists").value)
        self.assertEqual(rt.stats["by_node"], {"exists": 1})
        rt.update(remove_definitions=("bad",))
        self.assertFalse(rt.demand("exists").value)

    def test_new_query_member_can_replace_top_result(self):
        rt = I.Runtime({"doc:a": 3, "doc:b": 1},
                       {"winner": I.Definition("top", "1", "doc:")}, registry())
        self.assertEqual(rt.demand("winner").value, "doc:a")
        rt.update({"doc:c": 9})
        self.assertEqual(rt.demand("winner").value, "doc:c")
        rt.update(remove=("doc:c",))
        self.assertEqual(rt.demand("winner").value, "doc:a")

    def test_empty_membership_and_aba_provenance(self):
        rt = I.Runtime({}, {"items": I.Definition("scan", "1", "doc:")}, registry())
        before = rt.demand("items")
        rt.update({"doc:x": {"text": "hello"}})
        self.assertEqual(rt.demand("items").value, {"doc:x": {"text": "hello"}})
        rt.update(remove=("doc:x",))
        after = rt.demand("items")
        self.assertEqual(after.value, {})
        self.assertNotEqual(after.evidence_identity, before.evidence_identity)

    def test_membership_value_cutoff_with_existing_value_change(self):
        rt = I.Runtime({"doc:a": 1}, {"keys": I.Definition("keys", "1", "doc:")}, registry())
        before = rt.demand("keys")
        rt.reset_stats()
        rt.update({"doc:a": 2})
        after = rt.demand("keys")
        self.assertEqual(after.value, ["doc:a"])
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        self.assertNotEqual(after.evidence_identity, before.evidence_identity)

    def test_unrelated_prefix_update_reuses_clean_node(self):
        rt = I.Runtime({"doc:a": 1}, {"items": I.Definition("scan", "1", "doc:")}, registry())
        first = rt.demand("items")
        rt.reset_stats()
        rt.update({"other:x": 4})
        last = rt.demand("items")
        self.assertEqual(last.evidence_identity, first.evidence_identity)
        self.assertNotEqual(last.snapshot_sha256, first.snapshot_sha256)
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        self.assertEqual(rt.stats["validations"], 0)

    def test_exact_type_equality_bool_int_and_float(self):
        rt = I.Runtime({"x": True}, {"a": I.Definition("read", "1", {"id": "x"})}, registry())
        self.assertIs(rt.demand("a").value, True)
        for new in (1, 1.0, False, 0, -0.0):
            rt.reset_stats()
            rt.update({"x": new})
            value = rt.demand("a").value
            self.assertIs(type(value), type(new))
            self.assertEqual(rt.stats["evaluator_calls"], 1)

    def test_definition_and_implementation_version_replacement(self):
        reg = registry().register("read", "2", lambda r, p: r.get(p["id"]) * 10)
        rt = I.Runtime({"x": 2, "y": 7}, {"a": I.Definition("read", "1", {"id": "x"})}, reg)
        self.assertEqual(rt.demand("a").value, 2)
        rt.update(definitions={"a": I.Definition("read", "2", {"id": "x"})})
        self.assertEqual(rt.demand("a").value, 20)
        rt.update(definitions={"a": I.Definition("read", "2", {"id": "y"})})
        self.assertEqual(rt.demand("a").value, 70)

    def test_registry_is_pinned_and_duplicate_version_refused(self):
        reg = registry()
        rt = I.Runtime({}, {}, reg)
        with self.assertRaises(I.ContractError):
            reg.register("read", "1", lambda r, p: 9)
        reg.register("new", "1", lambda r, p: 1)
        with self.assertRaises(I.ContractError):
            rt.update(definitions={"n": I.Definition("new", "1")})

    def test_all_inputs_outputs_params_and_exports_are_defensive(self):
        facts = {"x": {"a": [1]}}
        params = {"id": "x"}
        definition = I.Definition("read", "1", params)
        rt = I.Runtime(facts, {"n": definition}, registry())
        facts["x"]["a"].append(2)
        params["id"] = "missing"
        definition.params["id"] = "other"
        rec = rt.demand("n")
        rec.value["a"].append(3)
        rec.to_record()["value"]["a"].append(4)
        rt.export()["facts"]["x"]["a"].append(5)
        self.assertEqual(rt.demand("n").value, {"a": [1]})

    def test_dynamic_cycles_refused_then_recover(self):
        rt = I.Runtime({"selector": "a", "leaf": 5}, {
            "a": I.Definition("branch", "1", {"selector": "selector"})}, registry())
        with self.assertRaises(I.CycleError):
            rt.demand("a")
        rt.update({"selector": "leaf"})
        self.assertEqual(rt.demand("a").value, 5)
        rt.update({"selector": "a"})
        with self.assertRaises(I.CycleError):
            rt.demand("a")
        rt.update({"selector": "leaf"})
        self.assertEqual(rt.demand("a").value, 5)

    def test_failed_parent_never_publishes_stale_value(self):
        reg = registry().register("divide", "1", lambda r, p: r.get("child") / r.get("denominator"))
        rt = I.Runtime({"x": 2, "denominator": 1}, {
            "child": I.Definition("read", "1", {"id": "x"}),
            "parent": I.Definition("divide", "1")}, reg)
        self.assertEqual(rt.demand("parent").value, 2)
        rt.update({"x": 6, "denominator": 0})
        with self.assertRaises(ZeroDivisionError):
            rt.demand("parent")
        with self.assertRaises(ZeroDivisionError):
            rt.demand("parent")
        rt.update({"denominator": 2})
        self.assertEqual(rt.demand("parent").value, 3)

    def test_caught_failed_child_read_cannot_create_untracked_cached_fallback(self):
        def caught(reader, params):
            try:
                return reader.get("child")
            except ZeroDivisionError:
                return "fallback"
        reg = (registry().register("divide", "1", lambda r, p: 6 / r.get("denominator"))
               .register("caught", "1", caught))
        rt = I.Runtime({"denominator": 0}, {
            "child": I.Definition("divide", "1"), "parent": I.Definition("caught", "1")}, reg)
        with self.assertRaisesRegex(I.ContractError, "failed tracked read"):
            rt.demand("parent")
        rt.update({"denominator": 2})
        self.assertEqual(rt.demand("parent").value, 3)

    def test_caught_failure_taint_propagates_transitively_after_previous_success(self):
        def caught(reader, target):
            try:
                return reader.get(target)
            except Exception:
                return "fallback"
        reg = (registry().register("divide", "1", lambda r, p: 6 / r.get("denominator"))
               .register("caught", "1", caught))
        rt = I.Runtime({"denominator": 2}, {
            "child": I.Definition("divide", "1"),
            "parent": I.Definition("caught", "1", "child"),
            "grandparent": I.Definition("caught", "1", "parent")}, reg)
        self.assertEqual(rt.demand("grandparent").value, 3)
        rt.update({"denominator": 0})
        # Cached dependency validation may fail before callbacks rerun; both
        # paths refuse publication instead of returning old success/fallback.
        with self.assertRaises((I.ContractError, ZeroDivisionError)):
            rt.demand("grandparent")
        rt.update({"denominator": 3})
        self.assertEqual(rt.demand("grandparent").value, 2)
        self.assertEqual(rt.demand("grandparent").to_record(), rt.cold("grandparent").to_record())

    def test_invalid_updates_are_atomic_and_cas_checked(self):
        rt = I.Runtime({"x": 2}, {"n": I.Definition("read", "1", {"id": "x"})}, registry())
        before, rec = rt.snapshot_identity, rt.demand("n")
        invalid = [lambda: rt.update({"x": 4, "bad": float("nan")}),
                   lambda: rt.update({"n": 4}),
                   lambda: rt.update({"x": 4}, remove=("x",)),
                   lambda: rt.update(remove=("missing",)),
                   lambda: rt.update({"x": 4}, expected_revision=1),
                   lambda: rt.update(definitions={"m": I.Definition("abs", "unregistered", "x")})]
        for call in invalid:
            with self.assertRaises(I.ContractError):
                call()
            self.assertEqual(rt.snapshot_identity, before)
            self.assertEqual(rt.demand("n"), rec)

    def test_fork_is_independent_and_reuses_valid_cache(self):
        rt = I.Runtime({"x": 2}, {"n": I.Definition("read", "1", {"id": "x"})}, registry(), "root")
        before = rt.demand("n")
        branch = rt.fork("branch")
        self.assertEqual(branch.demand("n").value, 2)
        self.assertEqual(branch.stats["evaluator_calls"], 0)
        self.assertNotEqual(branch.snapshot_identity, rt.snapshot_identity)
        branch.update({"x": 3})
        self.assertEqual(branch.demand("n").value, 3)
        self.assertEqual(rt.demand("n"), before)
        rt.update({"x": 4})
        self.assertEqual(branch.demand("n").value, 3)

    def test_restore_cold_uses_validated_inputs_and_reproduces_receipts(self):
        reg = registry()
        rt = I.Runtime({"x": 2}, {"n": I.Definition("read", "1", {"id": "x"})}, reg)
        rt.demand("n")
        rt.update({"x": 3})
        current = rt.demand("n")
        restored = I.Runtime.restore(json.loads(json.dumps(rt.export())), reg)
        self.assertEqual(restored.snapshot_identity, rt.snapshot_identity)
        self.assertEqual(restored.stats["evaluator_calls"], 0)
        self.assertEqual(restored.demand("n").to_record(), current.to_record())
        bad = rt.export()
        bad["revision"] = True
        with self.assertRaises(I.ContractError):
            I.Runtime.restore(bad, reg)
        bad = rt.export()
        bad["input_stamps"].clear()
        with self.assertRaises(I.ContractError):
            I.Runtime.restore(bad, reg)
        bad = rt.export()
        bad["cache"] = {"n": 9}
        with self.assertRaises(I.ContractError):
            I.Runtime.restore(bad, reg)

    def test_current_receipt_validation_detects_tamper_and_snapshot_changes(self):
        rt = I.Runtime({"x": 2}, {"n": I.Definition("read", "1", {"id": "x"})}, registry())
        receipt = rt.demand("n")
        self.assertTrue(rt.validate(receipt))
        self.assertFalse(rt.validate(replace(receipt, _value="99")))
        rt.update({"unrelated": 4})
        self.assertFalse(rt.validate(receipt))
        self.assertTrue(rt.validate(rt.demand("n")))

    def test_receipt_validation_rejects_equal_python_but_different_json_types(self):
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1", {"id": "x"})}, registry())
        rec = rt.demand("n")
        self.assertFalse(rt.validate(replace(rec, _value="true")))
        self.assertFalse(rt.validate(replace(rec, _value="1.0")))
        self.assertFalse(rt.validate(replace(rec, revision=False)))

    def test_reader_lifetime_and_update_during_evaluation(self):
        held = []
        reg = registry().register("hold", "1", lambda r, p: held.append(r) or r.get("x"))
        rt = I.Runtime({"x": 2}, {"n": I.Definition("hold", "1")}, reg)
        self.assertEqual(rt.demand("n").value, 2)
        with self.assertRaises(I.ContractError):
            held[0].get("x")
        captured = []
        reg = registry().register("mutate", "1", lambda r, p: captured[0].update({"x": 9}))
        rt = I.Runtime({"x": 2}, {"n": I.Definition("mutate", "1")}, reg)
        captured.append(rt)
        before = rt.snapshot_identity
        with self.assertRaises(I.ContractError):
            rt.demand("n")
        self.assertEqual(rt.snapshot_identity, before)

    def test_evidence_read_exposes_only_tracked_content_and_expires(self):
        held = []
        reg = registry().register("evidence", "1", lambda r, p: held.append(r) or r.evidence(p))
        rt = I.Runtime({"x": 2}, {"child": I.Definition("read", "1", {"id": "x"}),
                       "proof": I.Definition("evidence", "1", "child")}, reg)
        first = rt.demand("proof")
        self.assertEqual(set(first.value), {"node_id", "value", "definition", "definition_stamp",
                                           "dependencies", "evidence_identity"})
        rt.update({"unrelated": 9})
        self.assertEqual(rt.demand("proof").value, first.value)
        rt.update(definitions={"child": I.Definition("read", "1", {"id": "x"})})
        second = rt.demand("proof")
        self.assertEqual(second.value["value"], first.value["value"])
        self.assertNotEqual(second.value["evidence_identity"], first.value["evidence_identity"])
        self.assertEqual(second.to_record(), rt.cold("proof").to_record())
        with self.assertRaises(I.ContractError):
            held[0].evidence("x")
        rt.update(remove_definitions=("child",))
        self.assertIsNone(rt.demand("proof").value)
        rt.update({"child": 2})
        self.assertIsNone(rt.demand("proof").value["definition"])

    def test_non_json_and_implicit_type_coercions_refused(self):
        for value in ((1, 2), {1: "x"}, {"x"}, float("inf")):
            with self.assertRaises(I.ContractError):
                I.Runtime({"x": value}, {}, registry())
        reg = registry().register("tuple", "1", lambda r, p: (1, 2))
        rt = I.Runtime({}, {"n": I.Definition("tuple", "1")}, reg)
        with self.assertRaises(I.ContractError):
            rt.demand("n")

    def test_multiple_observation_modes_same_dependency_can_be_replaced(self):
        def mixed(r, p):
            return [r.get("x"), r.get("x", observe="evidence"), r.exists("x")]
        reg = registry().register("mixed", "1", mixed)
        rt = I.Runtime({"x": 2}, {"n": I.Definition("mixed", "1")}, reg)
        self.assertEqual(rt.demand("n").value, [2, 2, True])
        rt.update({"x": 3})
        self.assertEqual(rt.demand("n").value, [3, 3, True])
        rt.update(remove_definitions=("n",))
        rt.update({"x": 4})

    def test_node_input_replacement_preserves_membership_and_dependencies(self):
        rt = I.Runtime({"x": 2}, {"n": I.Definition("read", "1", {"id": "x"}),
                                  "out": I.Definition("read", "1", {"id": "n"}),
                                  "inputs": I.Definition("keys", "1", "n")}, registry())
        self.assertEqual(rt.demand("out").value, 2)
        self.assertEqual(rt.demand("inputs").value, [])
        rt.update({"n": 8}, remove_definitions=("n",))
        self.assertEqual(rt.demand("out").value, 8)
        self.assertEqual(rt.demand("inputs").value, ["n"])
        rt.update(remove=("n",), definitions={"n": I.Definition("abs", "1", "x")})
        self.assertEqual(rt.demand("out").value, 2)
        self.assertEqual(rt.demand("inputs").value, [])

    def test_explanation_separates_equal_values_changed_branch_and_support(self):
        rt = I.Runtime({"selector": "left", "left": 2, "right": 2}, {
            "a": I.Definition("branch", "1", {"selector": "selector"})}, registry())
        old = rt.demand("a")
        rt.update({"selector": "right"})
        new = rt.demand("a")
        explanation = I.explain_change(old, new)
        self.assertFalse(explanation["value_changed"])
        self.assertTrue(explanation["evidence_changed"])
        self.assertEqual([d["key"] for d in explanation["added_reads"]], ["right"])
        self.assertEqual([d["key"] for d in explanation["removed_reads"]], ["left"])
        self.assertEqual([d["key"] for d in explanation["changed_observations"]], ["selector"])
        self.assertFalse(rt.explain("a")["minimal_semantic_cause_claimed"])

    def test_existing_positive_closure_is_a_registered_solver_leaf(self):
        import live_incremental as H
        reg = I.register_positive_closure(registry())
        snapshot = H.Snapshot("logic", 0, ("a", "b"), ("a",),
                              (H.Rule("ab", "b", ("a",)), H.Rule("ba", "a", ("b",))))
        rt = I.Runtime({"rules": snapshot.to_record(), "other": 0}, {
            "closure": I.Definition("prlm.positive-closure", "1", {"snapshot": "rules"})}, reg)
        self.assertEqual(rt.demand("closure").value, ["a", "b"])
        rt.reset_stats()
        rt.update({"other": 1})
        self.assertEqual(rt.demand("closure").value, ["a", "b"])
        self.assertEqual(rt.stats["evaluator_calls"], 0)
        snapshot = H.Snapshot("logic", 1, snapshot.atoms, (), snapshot.rules)
        rt.update({"rules": snapshot.to_record()})
        self.assertEqual(rt.demand("closure").value, [])
        self.assertEqual(rt.demand("closure").to_record(), rt.cold("closure").to_record())

    def test_random_dynamic_programs_match_independent_oracle_and_cold_1000_updates(self):
        def expression(reader, params):
            if params["kind"] == "sum":
                return sum(reader.get(k, 0) for k in params["inputs"])
            return reader.get(params["inputs"][int(bool(reader.get(params["selector"], 0)))], 0)
        reg = I.Registry().register("expression", "1", expression)
        rng = random.Random(32891)
        facts = {f"x{i}": rng.randrange(-2, 3) for i in range(12)}
        definitions = {}
        for i in range(24):
            candidates = list(facts) + list(definitions)
            params = {"kind": "sum", "inputs": rng.sample(candidates, 3)} if i % 3 else {
                "kind": "branch", "inputs": rng.sample(candidates, 2), "selector": f"x{i % 12}"}
            definitions[f"n{i}"] = I.Definition("expression", "1", params)
        rt = I.Runtime(facts, definitions, reg)
        def oracle(key):
            if key not in definitions:
                return facts.get(key, 0)
            p = definitions[key].params
            if p["kind"] == "sum":
                return sum(oracle(k) for k in p["inputs"])
            return oracle(p["inputs"][int(bool(facts.get(p["selector"], 0)))])
        for _ in range(1000):
            key = f"x{rng.randrange(12)}"
            if key in facts and rng.randrange(7) == 0:
                del facts[key]
                rt.update(remove=(key,))
            else:
                facts[key] = rng.randrange(-3, 4)
                rt.update({key: facts[key]})
            target = f"n{rng.randrange(24)}"
            got = rt.demand(target)
            self.assertEqual(got.value, oracle(target))
            self.assertEqual(got.to_record(), rt.cold(target).to_record())


if __name__ == "__main__":
    unittest.main()
