"""Independent integration attacks on incremental context and policy repair."""
import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading

import incremental_runtime as R
import incremental_examples as E
import incremental_policy as P
import incremental_journal as J


class CrossDomainTests(unittest.TestCase):
    def test_retrieval_insertion_withdrawal_and_unrelated_update(self):
        result = E.retrieval_scenario()
        self.assertEqual(result["selected_after_insertion"], ["document/z", "document/a"])
        self.assertEqual(result["after_withdrawal"], result["initial"])
        self.assertTrue(result["unrelated_edit_callback_reuse"])

    def test_release_recertifies_equal_bytes_and_refuses_new_deny(self):
        result = E.release_scenario()
        self.assertTrue(result["initial_eligible"])
        self.assertTrue(result["same_artifact_new_origin_requalified"])
        self.assertTrue(result["value_only_label_callback_retained"])
        self.assertFalse(result["new_revocation_eligible"])
        self.assertTrue(result["withdrawn_revocation_eligible"])
        self.assertFalse(result["changed_artifact_stale_test_eligible"])

    def test_coupled_policy_retains_dominated_candidates_and_reweights_without_callbacks(self):
        result = E.coupled_policy_scenario()
        self.assertEqual(result["initial_selected"], "small+checked")
        self.assertEqual(result["weight_only_selected"], "small+none")
        self.assertEqual(result["weight_only_new_candidate_callbacks"], 0)
        self.assertEqual(result["after_dominator_denied_selected"], "large+none")
        self.assertNotIn("large+none", result["initial_frontier"])
        self.assertIn("large+none", result["after_dominator_denied_frontier"])
        self.assertTrue(result["cold_audit"]["verified"])

    def test_synthetic_comparison_counts_equal_work_and_dense_loss_case(self):
        report = E.benchmark(nodes=12, rounds=10, repeats=2)
        cases = {row["kind"]: row for row in report["cases"]}
        self.assertEqual(set(cases), {"sparse", "dense", "evidence_only"})
        for sample in cases["sparse"]["samples"]:
            self.assertEqual(sample["incremental_callbacks"]["leaf"], 1)
            self.assertEqual(sample["cold_callbacks"]["leaf"], 12)
        for sample in cases["dense"]["samples"]:
            self.assertEqual(sample["incremental_callbacks"]["leaf"], 12)
            self.assertEqual(sample["cold_callbacks"]["leaf"], 12)
        for sample in cases["evidence_only"]["samples"]:
            self.assertEqual(sample["incremental_callbacks"]["leaf"], 0)
            self.assertEqual(sample["cold_callbacks"]["leaf"], 12)
        # Timing is retained as observation, never asserted faster on every host.
        self.assertTrue(all(row["median_incremental_ns"] > 0 for row in cases.values()))


class PolicyCutTests(unittest.TestCase):
    def test_interleaved_update_cannot_publish_mixed_snapshot_optimum(self):
        registry = R.Registry()
        registry.register("candidate", "1", lambda reader, params: {
            "status": "eligible", "metrics": {"cost": reader.get("cost/" + params["candidate_id"])},
            "reasons": []})
        runtime = R.Runtime({"cost/a": 1, "cost/b": 2}, {}, registry, scope="policy-cut")
        controller = P.Controller(runtime)
        controller.configure(P.Policy("p", {"a": {}, "b": {}}, {"cost": "min"}, "candidate", "1"))
        original_demand = runtime.demand
        interleaved = []
        def demand_then_edit(key):
            receipt = original_demand(key)
            if key == controller.evaluation_key("a") and not interleaved:
                interleaved.append(True)
                # A real writer can be scheduled here because individual demands
                # finish before the next demand. The candidate evaluator is pure.
                runtime.update({"cost/a": 9})
            return receipt
        runtime.demand = demand_then_edit
        with self.assertRaises(R.RevisionConflict):
            controller.solve()
        runtime.demand = original_demand
        repaired = controller.solve()
        self.assertEqual(repaired["selected"], "b")
        self.assertTrue(controller.validate_current(repaired)["current"])


class JournalInterleavingTests(unittest.TestCase):
    def fixture(self, path):
        registry = R.Registry()
        registry.register("twice", "1", lambda r, p: r.get("input", observe="evidence") * 2)
        runtime = R.Runtime({"input": 1}, {"result": R.Definition("twice", "1", {})},
                            registry, scope="journal-system")
        journal = J.Journal(path, registry)
        head = journal.create("main", "initial", runtime)
        return registry, journal, head

    def test_two_journal_instances_admit_only_one_same_parent_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.sqlite"
            registry, journal, initial = self.fixture(path)
            peers = [J.Journal(path, registry), J.Journal(path, registry)]
            barrier = threading.Barrier(2)
            def submit(index):
                barrier.wait(timeout=5)
                try:
                    head = peers[index].commit("main", f"writer-{index}", expected_head=initial.event_id,
                                               updates={"input": index + 10})
                    return {"accepted": True, "head": head, "value": index + 10}
                except J.Conflict:
                    return {"accepted": False}
            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(submit, (0, 1)))
            winners = [row for row in outcomes if row["accepted"]]
            self.assertEqual(len(winners), 1)
            self.assertEqual(journal.head("main"), winners[0]["head"])
            self.assertEqual(J.Journal(path, registry).replay("main").demand("result").value,
                             winners[0]["value"] * 2)

    def test_evaluate_then_other_writer_invalidates_publication_and_recertification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.sqlite"
            registry, journal, initial = self.fixture(path)
            old_head, old_receipt = journal.evaluate("main", "result")
            peer = J.Journal(path, registry)
            # Same value, distinct admitted source lineage: outcome alone cannot
            # justify publishing the old source-sensitive derivation.
            advanced = peer.commit("main", "lineage-change", expected_head=initial.event_id,
                                   updates={"input": 1})
            with self.assertRaises(J.Conflict):
                journal.publish("main", "stale-head", expected_head=old_head.event_id, receipt=old_receipt)
            with self.assertRaises(J.StaleEvidence):
                journal.publish("main", "stale-evidence", expected_head=advanced.event_id, receipt=old_receipt)
            with self.assertRaises(J.StaleEvidence):
                journal.recertify("main", old_receipt)
            current_head, current_receipt = journal.evaluate("main", "result")
            publication = journal.publish("main", "fresh-publication", expected_head=current_head.event_id,
                                          receipt=current_receipt)
            self.assertEqual(publication["receipt"]["value"], old_receipt.value)
            self.assertNotEqual(current_receipt.evidence_identity, old_receipt.evidence_identity)
            self.assertEqual(peer.replay("main").demand("result").value, 2)

    def test_invalid_falsy_mapping_is_not_silently_admitted_as_noop(self):
        with tempfile.TemporaryDirectory() as directory:
            _, journal, initial = self.fixture(Path(directory) / "events.sqlite")
            for index, invalid in enumerate(([], False, 0, "")):
                with self.subTest(value=invalid), self.assertRaises((ValueError, TypeError)):
                    journal.commit("main", f"invalid-{index}", expected_head=initial.event_id,
                                   updates=invalid)
                self.assertEqual(journal.head("main"), initial)

    def test_idempotency_does_not_accept_json_coercion_alias_for_invalid_request(self):
        with tempfile.TemporaryDirectory() as directory:
            _, journal, initial = self.fixture(Path(directory) / "events.sqlite")
            original = journal.commit("main", "admitted-list", expected_head=initial.event_id,
                                      updates={"metadata": [1, 2]})
            with self.assertRaises((ValueError, TypeError)):
                journal.commit("main", "admitted-list", expected_head=initial.event_id,
                               updates={"metadata": (1, 2)})
            self.assertEqual(journal.head("main"), original)


class IndependentDifferentialTests(unittest.TestCase):
    def setup_runtime(self):
        registry = R.Registry()

        def choose(reader, params):
            return params["scale"] * reader.get(reader.get("selector")) + reader.get("optional", 0)

        def total(reader, params):
            return reader.get("choice") + sum(reader.scan("item/").values())

        registry.register("choose", "1", choose)
        registry.register("total", "1", total)
        facts = {"selector": "left", "left": 1, "right": 2, "item/a": 3}
        definitions = {"choice": R.Definition("choose", "1", {"scale": 1}),
                       "total": R.Definition("total", "1", {})}
        runtime = R.Runtime(facts, definitions, registry, scope="independent-differential")
        return runtime, registry, facts, definitions

    def test_400_adversarial_edits_against_direct_raw_input_oracle(self):
        runtime, registry, facts, definitions = self.setup_runtime()
        rng = random.Random(0xC011EC7)
        scale = 1
        for index in range(400):
            kind = index % 8
            updates, remove, changed = {}, (), None
            if kind == 0:
                updates = {"selector": rng.choice(("left", "right"))}
            elif kind == 1:
                updates = {rng.choice(("left", "right")): rng.randrange(-20, 21)}
            elif kind == 2:
                updates = {"optional": rng.randrange(-20, 21)}
            elif kind == 3:
                if "optional" in facts:
                    remove = ("optional",)
            elif kind == 4:
                updates = {f"item/{rng.randrange(9)}": rng.randrange(-20, 21)}
            elif kind == 5:
                members = sorted(k for k in facts if k.startswith("item/"))
                if members:
                    remove = (rng.choice(members),)
            elif kind == 6:
                updates = {"left": facts["left"]}  # equal value, changed admission lineage
            else:
                scale = 1 if scale == 3 else 3
                definitions["choice"] = R.Definition("choose", "1", {"scale": scale})
                changed = {"choice": definitions["choice"]}
            for key in remove:
                del facts[key]
            facts.update(updates)
            runtime.update(updates, remove=remove, definitions=changed)
            # This oracle is a direct formula over raw Python input data. It does
            # not call Runtime.cold, inspect receipts, or traverse its dependency graph.
            expected = (scale * facts[facts["selector"]] + facts.get("optional", 0)
                        + sum(v for k, v in facts.items() if k.startswith("item/")))
            with self.subTest(index=index, kind=kind):
                self.assertEqual(runtime.demand("total").value, expected)
                self.assertEqual(runtime.demand("total").value, expected)
                if index % 17 == 0:
                    restored = R.Runtime.restore(runtime.export(), registry)
                    self.assertEqual(restored.demand("total").value, expected)

    def test_fork_isolation_and_restore_after_different_event_sequences(self):
        runtime, registry, facts, definitions = self.setup_runtime()
        original = runtime.demand("total")
        branch = runtime.fork(scope="counterfactual")
        branch.update({"selector": "right", "right": 10, "optional": 5})
        self.assertEqual(branch.demand("total").value, 18)
        self.assertEqual(runtime.demand("total").value, original.value)
        runtime.update({"item/new": 7})
        self.assertEqual(runtime.demand("total").value, 11)
        self.assertEqual(branch.demand("total").value, 18)
        restored = R.Runtime.restore(branch.export(), registry)
        self.assertEqual(restored.demand("total").value, 18)
        self.assertNotEqual(restored.scope, runtime.scope)

    def test_failed_evaluation_cannot_publish_previous_success(self):
        registry = R.Registry()

        def may_fail(reader, params):
            value = reader.get("input")
            if value < 0:
                raise ValueError("negative input rejected")
            return value * 2

        def parent(reader, params):
            return reader.get("child") + 1

        registry.register("may-fail", "1", may_fail)
        registry.register("parent", "1", parent)
        runtime = R.Runtime({"input": 4}, {
            "child": R.Definition("may-fail", "1", {}),
            "parent": R.Definition("parent", "1", {}),
        }, registry, scope="failed-evaluation")
        self.assertEqual(runtime.demand("parent").value, 9)
        runtime.update({"input": -1})
        for _ in range(2):
            with self.assertRaises(ValueError):
                runtime.demand("parent")
        runtime.update({"input": 6})
        self.assertEqual(runtime.demand("parent").value, 13)

    def test_same_values_new_implementation_revision_changes_output(self):
        registry = R.Registry()
        registry.register("transform", "1", lambda r, p: r.get("input") + 1)
        registry.register("transform", "2", lambda r, p: r.get("input") + 2)
        runtime = R.Runtime({"input": 9}, {"output": R.Definition("transform", "1", {})},
                            registry, scope="implementation-change")
        old = runtime.demand("output")
        runtime.update(definitions={"output": R.Definition("transform", "2", {})})
        new = runtime.demand("output")
        self.assertEqual(old.value, 10)
        self.assertEqual(new.value, 11)
        self.assertNotEqual(old.evidence_identity, new.evidence_identity)


if __name__ == "__main__":
    unittest.main()
