"""Epistemic, temporal, delivery and replay controls for live source admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import tempfile
import threading
import unittest

import incremental_journal as J
import incremental_runtime as R
import live_knowledge as K


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "events.sqlite"
        self.registry = K.install(R.Registry())
        self.journal = J.Journal(self.path, self.registry)
        self.live = K.Knowledge.bootstrap(self.journal, "main", "genesis",
                                          {"a": "epoch-1", "b": "epoch-1"})
        self.live.define_query("query-p", "p", {"predicate": "available", "subject": 7}, ["a", "b"])
        self.prop = {"predicate": "available", "subject": 7}

    def tearDown(self):
        self.temp.cleanup()

    def value(self, query="p"):
        return self.live.current_query(query)[1].value["value"]

    def evidence(self, query="p"):
        return self.live.current_query(query)[1].value["evidence"]

    def claim(self, event, source, seq, claim_id="one", **kwargs):
        return K.assertion(event, source, "epoch-1", seq, claim_id, self.prop, **kwargs)

    def test_four_values_keep_support_and_refutation_independent(self):
        self.assertEqual(self.value()["truth"], "neither")
        self.live.admit("positive", [self.claim("a1", "a", 1)])
        self.assertEqual(self.value()["truth"], "true")
        self.live.admit("negative", [self.claim("b1", "b", 1, polarity="refute")])
        self.assertEqual(self.value()["truth"], "both")
        self.live.admit("withdraw-positive", [K.retraction("a2", "a", "epoch-1", 2, "one", "a1")])
        self.assertEqual(self.value()["truth"], "false")
        self.live.admit("withdraw-negative", [K.retraction("b2", "b", "epoch-1", 2, "one", "b1")])
        self.assertEqual(self.value()["truth"], "neither")

    def test_complete_empty_is_neither_until_closed_world_interpretation_is_chosen(self):
        self.live.define_query("query-closed", "closed", self.prop, ["a", "b"], absence_as_negative=True)
        self.assertEqual(self.value("closed")["truth"], "neither")
        self.live.admit("one-cover", [K.watermark("a-cover", "a", "epoch-1", 1, self.prop, 10)])
        self.assertEqual(self.value()["coverage"], "incomplete")
        self.assertEqual(self.value()["absence"], "unknown")
        self.live.admit("all-cover", [K.watermark("b-cover", "b", "epoch-1", 1, self.prop, 10)])
        self.assertEqual(self.value()["truth"], "neither")
        self.assertEqual(self.value()["absence"], "established")
        self.assertEqual(self.value("closed")["truth"], "false")
        self.assertTrue(self.value("closed")["closed_world_refutation"])
        self.live.admit("clock-after-cover", [], clock=11)
        self.assertEqual(self.value("closed")["truth"], "neither")

    def test_quorum_counts_distinct_sources_not_duplicated_claims(self):
        self.live.define_query("quorum", "two", self.prop, ["a", "b"], positive_quorum=2)
        self.live.admit("many-a", [self.claim("a1", "a", 1, "first"), self.claim("a2", "a", 2, "second")])
        self.assertEqual(self.value("two")["truth"], "neither")
        self.assertEqual(self.value("two")["supporting_sources"], 1)
        self.live.admit("one-b", [self.claim("b1", "b", 1)])
        self.assertEqual(self.value("two")["truth"], "true")

    def test_unselected_sources_do_not_satisfy_quorum_or_coverage(self):
        self.live.define_query("a-only", "only-a", self.prop, ["a"])
        self.live.admit("b-input", [self.claim("b1", "b", 1), K.watermark("b2", "b", "epoch-1", 2, self.prop, 100)])
        self.assertEqual(self.value("only-a")["truth"], "neither")
        self.assertEqual(self.value("only-a")["coverage"], "incomplete")

    def test_clock_and_half_open_validity_are_explicit(self):
        self.live.admit("future", [self.claim("a1", "a", 1, valid_from=5, valid_until=9)])
        self.assertEqual(self.value()["truth"], "neither")
        self.live.admit("activate", [], clock=5)
        self.assertEqual(self.value()["truth"], "true")
        self.live.admit("expire", [], clock=9)
        self.assertEqual(self.value()["truth"], "neither")
        before = self.journal.head("main")
        with self.assertRaises(K.AdmissionError):
            self.live.admit("backwards", [], clock=8)
        self.assertEqual(self.journal.head("main"), before)

    def test_late_correction_invalidates_coverage_and_requires_predecessor(self):
        self.live.admit("initial", [self.claim("a1", "a", 1),
            K.watermark("a2", "a", "epoch-1", 2, self.prop, 100),
            K.watermark("b1", "b", "epoch-1", 1, self.prop, 100)], clock=20)
        self.assertEqual(self.value()["coverage"], "complete")
        with self.assertRaises(K.AdmissionError):
            self.live.admit("bad-prior", [self.claim("a3", "a", 3, polarity="refute")])
        self.live.admit("correct", [self.claim("a3", "a", 3, polarity="refute", prior="a1", valid_from=1)])
        self.assertEqual(self.value()["truth"], "false")
        self.assertEqual(self.value()["coverage"], "incomplete")
        self.live.admit("recertify", [K.watermark("a4", "a", "epoch-1", 4, self.prop, 100)])
        self.assertEqual(self.value()["coverage"], "complete")
        self.assertEqual(self.evidence()["refutation"][0]["recorded_clock"], 20)

    def test_correction_can_move_a_claim_between_propositions(self):
        self.live.define_query("query-q", "q", "different proposition", ["a", "b"])
        self.live.subscribe("sub", "both", ["p", "q"])
        self.live.admit("first", [self.claim("a1", "a", 1)])
        admitted = self.live.admit("move", [K.assertion("a2", "a", "epoch-1", 2,
            "one", "different proposition", prior="a1")])
        delivery = self.live.poll(after=admitted["delivery_cursor"] - 1)[0]
        self.assertEqual(delivery["values"]["p"]["truth"], "neither")
        self.assertEqual(delivery["values"]["q"]["truth"], "true")
        self.assertEqual(self.value()["truth"], "neither")

    def test_gap_and_stale_sequence_reject_entire_batch(self):
        before = self.journal.head("main")
        with self.assertRaises(K.SequenceGap):
            self.live.admit("gap", [self.claim("a1", "a", 1), self.claim("b2", "b", 2)])
        self.assertEqual(self.journal.head("main"), before)
        self.assertEqual(self.value()["truth"], "neither")
        self.live.admit("valid", [self.claim("a1", "a", 1)])
        with self.assertRaises(K.SequenceGap):
            self.live.admit("reuse-position", [self.claim("different", "a", 1, "other")])

    def test_rejected_gap_retains_old_cut_until_local_coverage_invalidation(self):
        self.live.define_query("closed-query", "closed", self.prop, ["a", "b"], absence_as_negative=True)
        self.live.subscribe("closed-sub", "absence", ["closed"])
        self.live.admit("covered", [K.watermark("a1", "a", "epoch-1", 1, self.prop, 10),
                                   K.watermark("b1", "b", "epoch-1", 1, self.prop, 10)])
        head = self.journal.head("main")
        self.assertEqual(self.value("closed")["truth"], "false")
        with self.assertRaises(K.SequenceGap):
            self.live.admit("gap", [self.claim("a3", "a", 3)])
        self.assertEqual(self.journal.head("main"), head)
        self.assertEqual(self.value("closed")["truth"], "false")
        invalidated = self.live.invalidate_coverage("detected-gap", "a", "Missing source sequence 2")
        self.assertEqual(self.value("closed")["truth"], "neither")
        self.assertEqual(self.value("closed")["absence"], "unknown")
        delivery = self.live.poll(after=invalidated["delivery_cursor"] - 1)[0]
        self.assertEqual(delivery["values"]["closed"]["truth"], "neither")
        evidence = self.evidence("closed")["latest_coverage_invalidations"]["a"]
        self.assertEqual(evidence["reason"], "Missing source sequence 2")
        self.assertEqual(evidence["event_id"], invalidated["event_id"])

    def test_invalidation_withdraws_all_scopes_retains_claims_and_fresh_watermark_restores_one(self):
        other = "second scope"
        self.live.define_query("query-other", "other", other, ["a"])
        self.live.admit("inputs", [self.claim("a1", "a", 1),
            K.watermark("a2", "a", "epoch-1", 2, self.prop, 10),
            K.watermark("a3", "a", "epoch-1", 3, other, 10),
            K.watermark("b1", "b", "epoch-1", 1, self.prop, 10)])
        self.assertEqual(self.value()["truth"], "true")
        self.assertEqual(self.value()["coverage"], "complete")
        self.assertEqual(self.value("other")["absence"], "established")
        self.live.invalidate_coverage("disconnect", "a", "Transport disconnected")
        self.assertEqual(self.value()["truth"], "true")
        self.assertEqual(self.value()["coverage"], "incomplete")
        self.assertEqual(self.value("other")["absence"], "unknown")
        self.live.admit("reattest", [K.watermark("a4", "a", "epoch-1", 4, other, 10)])
        self.assertEqual(self.value("other")["absence"], "established")
        self.assertEqual(self.value()["coverage"], "incomplete")
        self.assertEqual(self.evidence()["support"][0]["event_id"], "a1")

    def test_coverage_invalidation_is_replayable_idempotent_and_does_not_advance_source_sequence(self):
        self.live.subscribe("sub", "truth", ["p"], observe="evidence")
        self.live.admit("cover", [K.watermark("a1", "a", "epoch-1", 1, self.prop, 10)])
        expected = self.journal.head("main").event_id
        first = self.live.invalidate_coverage("disconnect", "a", "Lost connection", expected_head=expected)
        self.live.admit("recover", [K.watermark("a2", "a", "epoch-1", 2, self.prop, 20)])
        head = self.journal.head("main")
        self.assertEqual(self.live.invalidate_coverage("disconnect", "a", "Lost connection", expected_head=expected), first)
        self.assertEqual(self.journal.head("main"), head)
        with self.assertRaises(J.Conflict):
            self.live.invalidate_coverage("disconnect", "a", "Different reason", expected_head=expected)
        reopened = K.Knowledge(J.Journal(self.path, self.registry), "main")
        self.assertEqual(reopened.current("truth")[1].to_record(), self.live.current("truth")[1].to_record())
        self.assertEqual(reopened.journal.replay("main").demand(reopened.bundle_node("truth")).to_record(),
                         reopened.current("truth")[1].to_record())

    def test_epoch_restart_retracts_old_support_and_fences_old_events(self):
        original = self.claim("a1", "a", 1)
        self.live.admit("first", [original])
        self.live.admit("restart", [K.restart("a2", "a", "epoch-1", 2, "epoch-2")])
        self.assertEqual(self.value()["truth"], "neither")
        with self.assertRaises(K.AdmissionError):
            self.live.admit("old-epoch", [self.claim("a3", "a", 3, "other")])
        self.live.admit("old-duplicate", [original])
        self.assertEqual(self.value()["truth"], "neither")
        self.live.admit("new-epoch", [K.assertion("new-a1", "a", "epoch-2", 1, "one", self.prop)])
        self.assertEqual(self.value()["truth"], "true")
        with self.assertRaises(K.AdmissionError):
            self.live.admit("aba-epoch", [K.restart("new-a2", "a", "epoch-2", 2, "epoch-1")])

    def test_exact_batch_retry_returns_original_outcome_after_branch_advances(self):
        expected = self.journal.head("main").event_id
        event = self.claim("a1", "a", 1)
        original = self.live.admit("first", [event], expected_head=expected)
        self.live.admit("later", [self.claim("b1", "b", 1, polarity="refute")])
        head = self.journal.head("main")
        self.assertEqual(self.live.admit("first", [event], expected_head=expected), original)
        self.assertEqual(self.journal.head("main"), head)
        changed = R.clone(event); changed["body"]["payload"] = "new bytes"
        with self.assertRaises(J.Conflict):
            self.live.admit("first", [changed], expected_head=expected)

    def test_exact_source_retry_and_invalid_json_do_not_alias(self):
        event = self.claim("a1", "a", 1, payload=[1, 2])
        self.live.admit("first", [event])
        result = self.live.admit("new-batch-same-event", [event])
        self.assertEqual(result["admitted_source_events"], [])
        mutated = R.clone(event); mutated["body"]["payload"] = (1, 2)
        with self.assertRaises(R.ContractError):
            self.live.admit("first", [mutated])
        mutated = R.clone(event); mutated["source"] = "b"
        with self.assertRaises(J.Conflict):
            self.live.admit("same-event-other-source", [mutated])

    def test_atomic_batch_delivery_never_exposes_an_intermediate_epistemic_state(self):
        self.live.subscribe("sub", "truth", ["p"])
        result = self.live.admit("both-at-once", [self.claim("a1", "a", 1),
                               self.claim("b1", "b", 1, polarity="refute")])
        deliveries = self.live.poll(after=1)
        self.assertEqual(len(deliveries), 1)
        self.assertEqual(deliveries[0]["values"]["p"]["truth"], "both")
        self.assertEqual(deliveries[0]["source_revision"], result["revision"])
        self.assertEqual(deliveries[0]["source_events"], ["a1", "b1"])
        head, receipt = self.live.current("truth")
        self.assertEqual(head.revision, result["revision"])
        self.assertEqual(receipt.snapshot_sha256, head.state_id)
        self.assertEqual(receipt.value["p"]["value"], deliveries[0]["values"]["p"])
        self.journal.publish("main", "publish-atomic-bundle", expected_head=head.event_id, receipt=receipt)

    def test_value_and_evidence_subscriptions_distinguish_equal_value_correction(self):
        self.live.subscribe("value-sub", "value", ["p"], observe="value")
        self.live.subscribe("evidence-sub", "evidence", ["p"], observe="evidence")
        first = self.live.admit("first", [self.claim("a1", "a", 1)])
        correction = self.live.admit("new-support", [self.claim("a2", "a", 2, prior="a1")])
        delivery = self.live.poll(after=first["delivery_cursor"])
        self.assertEqual(len(delivery), 1)
        self.assertEqual(delivery[0]["subscription_id"], "evidence")
        self.assertFalse(delivery[0]["value_changed"])
        self.assertTrue(delivery[0]["support_changed"])
        self.assertEqual(delivery[0]["evidence"]["p"]["support"][0]["event_id"], "a2")
        self.assertEqual(correction["delivery_cursor"], first["delivery_cursor"] + 1)

    def test_unrelated_proposition_preserves_query_evidence(self):
        self.live.subscribe("sub", "truth", ["p"], observe="evidence")
        self.live.admit("first", [self.claim("a1", "a", 1)])
        _, old = self.live.current_query("p")
        result = self.live.admit("unrelated", [K.assertion("a2", "a", "epoch-1", 2,
                                                        "another", "another proposition")])
        _, new = self.live.current_query("p")
        self.assertEqual(old.evidence_identity, new.evidence_identity)
        self.assertNotEqual(old.snapshot_sha256, new.snapshot_sha256)
        self.assertEqual(result["delivery_sequences"], [])

    def test_reopen_and_cold_replay_preserve_delivery_and_current_bundle(self):
        self.live.subscribe("sub", "truth", ["p"], observe="evidence")
        self.live.admit("first", [self.claim("a1", "a", 1)])
        before = self.live.current("truth")[1]
        delivered = self.live.poll()
        reopened = K.Knowledge(J.Journal(self.path, self.registry), "main")
        self.assertEqual(reopened.poll(), delivered)
        self.assertEqual(reopened.current("truth")[1].to_record(), before.to_record())
        self.assertEqual(reopened.audit_current("truth").to_record(), before.to_record())
        replayed = reopened.journal.replay("main")
        self.assertEqual(replayed.demand(reopened.bundle_node("truth")).to_record(), before.to_record())

    def test_branch_has_independent_claims_deliveries_and_idempotency_scope(self):
        self.live.subscribe("sub", "truth", ["p"])
        head = self.journal.head("main")
        self.journal.fork("main", "what-if", "fork", expected_head=head.event_id)
        branch = K.Knowledge(self.journal, "what-if")
        event = self.claim("a1", "a", 1)
        self.live.admit("same-batch-id", [event])
        branch.admit("same-batch-id", [self.claim("b1", "b", 1, polarity="refute")])
        self.assertEqual(self.value()["truth"], "true")
        self.assertEqual(branch.current_query("p")[1].value["value"]["truth"], "false")
        self.assertEqual(branch.poll()[-1]["branch"], "what-if")
        self.assertNotEqual(branch.current("truth")[1].scope, self.live.current("truth")[1].scope)

    def test_poll_ack_is_durable_monotone_and_caller_owned(self):
        self.live.subscribe("sub", "truth", ["p"])
        self.live.admit("first", [self.claim("a1", "a", 1)])
        first = self.live.poll(limit=1)
        self.assertEqual(len(first), 1)
        self.assertEqual(self.live.poll(limit=1), first)  # polling does not auto-ack
        self.live.acknowledge("ack", "worker", first[0]["sequence"])
        reopened = K.Knowledge(J.Journal(self.path, self.registry), "main")
        self.assertEqual(reopened.acknowledged("worker"), 1)
        self.assertEqual(len(reopened.poll(after=reopened.acknowledged("worker"))), 1)
        with self.assertRaises(K.AdmissionError):
            self.live.acknowledge("too-far", "worker", 100)
        with self.assertRaises(K.AdmissionError):
            self.live.acknowledge("retreat", "worker", 0)

    def test_unsubscribe_stops_future_delivery_without_erasing_history(self):
        self.live.subscribe("sub", "truth", ["p"])
        self.live.unsubscribe("unsub", "truth")
        result = self.live.admit("first", [self.claim("a1", "a", 1)])
        self.assertEqual(result["delivery_sequences"], [])
        self.assertEqual(len(self.live.poll()), 1)
        with self.assertRaises(KeyError):
            self.live.current("truth")
        self.live.subscribe("resub", "truth", ["p"])
        self.assertEqual(self.live.poll()[-1]["values"]["p"]["truth"], "true")

    def test_external_mutation_cannot_change_stored_requests_or_deliveries(self):
        event = self.claim("a1", "a", 1, payload={"items": [1]})
        self.live.subscribe("sub", "truth", ["p"])
        result = self.live.admit("first", [event])
        event["body"]["payload"]["items"].append(2)
        result["admitted_source_events"].append("invented")
        delivered = self.live.poll()
        delivered[-1]["evidence"]["p"]["support"].clear()
        self.assertEqual(self.evidence()["support"][0]["payload"], {"items": [1]})
        self.assertEqual(len(self.live.poll()[-1]["evidence"]["p"]["support"]), 1)

    def test_invalid_source_schema_and_bool_numbers_are_not_coerced(self):
        examples = [self.claim("a1", "a", 1) for _ in range(4)]
        examples[0]["seq"] = True
        examples[1]["body"]["valid_from"] = False
        examples[2]["body"]["extra"] = 3
        examples[3]["body"]["valid_until"] = 0
        for event in examples:
            with self.subTest(event=event), self.assertRaises(K.AdmissionError):
                self.live.admit("invalid", [event])

    def test_declared_source_population_is_changeable_only_explicitly(self):
        with self.assertRaises(K.AdmissionError):
            self.live.define_query("unknown", "c-query", self.prop, ["c"])
        self.live.declare_source("declare-c", "c", "c-epoch")
        self.live.define_query("query-c", "c-query", self.prop, ["c"])
        self.live.admit("c-input", [K.assertion("c1", "c", "c-epoch", 1, "one", self.prop)])
        self.assertEqual(self.value("c-query")["truth"], "true")
        self.assertEqual(self.value()["truth"], "neither")

    def test_changed_query_interpretation_recomputes_subscription(self):
        self.live.subscribe("sub", "truth", ["p"])
        self.live.admit("first", [self.claim("a1", "a", 1)])
        changed = self.live.define_query("new-quorum", "p", self.prop, ["a", "b"], positive_quorum=2)
        self.assertTrue(changed["delivery_sequences"])
        self.assertEqual(self.live.poll()[-1]["values"]["p"]["truth"], "neither")

    def test_failed_projection_does_not_admit_source_or_partial_delivery(self):
        self.live.subscribe("sub", "truth", ["p"])
        head = self.journal.head("main")
        # A caller bypassing this admission API can corrupt its semantic inputs.
        # The next batch must fail before it is made durable.
        state = self.journal.checkout("main").export()
        query_key = next(key for key, value in state["facts"].items()
                         if "/query/" in key and value["query_id"] == "p")
        self.journal.commit("main", "external-invalid-query", expected_head=head.event_id,
                            updates={query_key: {"bad": "schema"}})
        before = self.journal.head("main")
        with self.assertRaises(K.AdmissionError):
            self.live.admit("must-not-commit", [self.claim("a1", "a", 1)])
        self.assertEqual(self.journal.head("main"), before)
        self.assertEqual(len(self.live.poll()), 1)

    def test_concurrent_source_batches_have_one_cas_winner(self):
        barrier = threading.Barrier(2)
        expected = self.journal.head("main").event_id
        def run(which):
            journal = J.Journal(self.path, self.registry)
            original = journal.commit
            def coordinated(*args, **kwargs):
                barrier.wait(timeout=10)
                return original(*args, **kwargs)
            journal.commit = coordinated
            live = K.Knowledge(journal, "main")
            try:
                return live.admit("race-" + which, [self.claim(which + "1", which, 1)], expected_head=expected)
            except J.Conflict:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(run, ["a", "b"]))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(self.value()["supporting_sources"], 1)

    def test_generated_histories_match_independent_epistemic_oracle(self):
        # Direct event interpretation below does not invoke the query evaluator
        # or its source/index helpers. Changes include contradictory supports,
        # corrections, expiry, withdrawal, temporal coverage and quorum edits.
        rng = random.Random(73419)
        model = {"a": {}, "b": {}}
        source_seq = {"a": 0, "b": 0}
        covers = {"a": None, "b": None}
        clock, quorum = 0, 1
        self.live.subscribe("sub", "truth", ["p"], observe="evidence")
        for index in range(80):
            source = rng.choice(["a", "b"])
            choice = rng.randrange(6)
            if choice == 0:
                clock += rng.randrange(4)
                self.live.admit(f"tick-{index}", [], clock=clock)
            elif choice == 1:
                source_seq[source] += 1
                covers[source] = max(clock + rng.randrange(4), covers[source] or 0)
                self.live.admit(f"cover-{index}", [K.watermark(f"event-{index}", source, "epoch-1",
                    source_seq[source], self.prop, covers[source])])
            elif choice == 2:
                quorum = 3 - quorum
                self.live.define_query(f"query-{index}", "p", self.prop, ["a", "b"], positive_quorum=quorum)
            else:
                claim_id = str(rng.randrange(4))
                prior = model[source].get(claim_id)
                source_seq[source] += 1
                event_id = f"event-{index}"
                if choice == 3 and prior is not None and prior["active"]:
                    event = K.retraction(event_id, source, "epoch-1", source_seq[source], claim_id, prior["event"])
                    model[source][claim_id] = {**prior, "event": event_id, "active": False}
                else:
                    polarity = rng.choice(["support", "refute"])
                    start = max(0, clock - rng.randrange(5))
                    end = None if rng.randrange(2) else max(start + 1, clock + rng.randrange(1, 5))
                    event = self.claim(event_id, source, source_seq[source], claim_id,
                        polarity=polarity, valid_from=start, valid_until=end,
                        prior=prior["event"] if prior is not None else None)
                    model[source][claim_id] = {"event": event_id, "active": True,
                        "polarity": polarity, "start": start, "end": end}
                covers[source] = None
                self.live.admit(f"mutation-{index}", [event])
            positive, negative = set(), set()
            for who, claims in model.items():
                for claim in claims.values():
                    if claim["active"] and claim["start"] <= clock and (claim["end"] is None or clock < claim["end"]):
                        (positive if claim["polarity"] == "support" else negative).add(who)
            pos, neg = len(positive) >= quorum, bool(negative)
            expected_truth = "both" if pos and neg else "true" if pos else "false" if neg else "neither"
            complete = all(mark is not None and mark >= clock for mark in covers.values())
            expected_absence = "refuted" if positive or negative else "established" if complete else "unknown"
            observed = self.value()
            self.assertEqual((observed["truth"], observed["absence"], observed["coverage"]),
                (expected_truth, expected_absence, "complete" if complete else "incomplete"), index)
            self.assertEqual(self.live.audit_current("truth").value["p"]["value"], observed)


if __name__ == "__main__":
    unittest.main()
