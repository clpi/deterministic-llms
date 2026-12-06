import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock

import live_context as C
import selective_policy as S


def context(question="q", unrelated="a", version="v1"):
    return C.Context({"question": question, "unrelated": unrelated, "model": version},
        {"answer": C.Node(("question", "model"), {"decoder": "sample", "seed": 7}),
         "report": C.Node(("answer", "unrelated"), {"renderer": 1})})


class ContextTests(unittest.TestCase):
    def test_precise_transitive_invalidation_and_rollback(self):
        a, b = context(), context(unrelated="b")
        self.assertEqual(b.delta(a)["changed"], ["report", "unrelated"])
        c = b.edit({"question": "new"})
        self.assertEqual(c.delta(b)["changed"], ["answer", "question", "report"])
        self.assertEqual(c.edit({"question": "q", "unrelated": "a"}).sha256, a.sha256)

    def test_graph_rejects_cycles_missing_deps_and_aliases(self):
        for facts, nodes in [({}, {"a": C.Node(("a",), {})}),
                             ({}, {"a": C.Node(("missing",), {})}),
                             ({"a": 1}, {"a": C.Node((), {})})]:
            with self.assertRaises(ValueError):
                C.Context(facts, nodes)

    def test_caller_mutation_does_not_change_frozen_context(self):
        f, desc = {"q": {"x": 1}}, {"v": [1]}
        c = C.Context(f, {"a": C.Node(("q",), desc)})
        before = c.sha256
        f["q"]["x"] = 9; desc["v"].append(2)
        self.assertEqual(c.sha256, before)
        self.assertEqual(c.to_dict()["facts"]["q"]["x"], 1)

    def test_persistent_snapshot_history_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            store = C.EvidenceStore(Path(d)/"cache.db")
            a, b = context(), context(question="next")
            store.remember(a); store.remember(b, a.sha256)
            self.assertEqual(store.restore(a.sha256).sha256, a.sha256)
            with sqlite3.connect(store.path) as db:
                db.execute("UPDATE contexts SET body=? WHERE sha=?", (b'{}', a.sha256))
            with self.assertRaises(C.IntegrityError):
                store.restore(a.sha256)

    def test_warm_cache_preserves_decision_and_only_removes_new_work(self):
        callback = Mock(return_value=S.Observation("sample7", "42", "42", 71))
        policy = S.Policy("p", 100, min_votes=1)
        with tempfile.TemporaryDirectory() as d:
            decisions, accounts = [], []
            for c in (context(), context(unrelated="b"), context()):
                rt = C.Runtime(Path(d)/"cache.db", c)
                a = rt.action("answer", S.Action("draw7", 100, callback), {"seed": 7})
                decisions.append(S.decide([a], policy)); accounts.append(rt.accounting())
            self.assertEqual(decisions[0], decisions[1]); self.assertEqual(decisions[1], decisions[2])
            self.assertEqual([x["new_consumed_cost"] for x in accounts], [71, 0, 0])
            self.assertEqual([x["logical_consumed_cost"] for x in accounts], [71]*3)
        callback.assert_called_once()

    def test_changed_problem_model_seed_each_requires_new_observation(self):
        callback = Mock(return_value=S.Observation("sample7", "42", "42", 71))
        with tempfile.TemporaryDirectory() as d:
            for c, seed in [(context(), 7), (context(question="x"), 7),
                            (context(version="v2"), 7), (context(), 8)]:
                rt = C.Runtime(Path(d)/"cache.db", c)
                rt.action("answer", S.Action("draw7", 100, callback), {"seed": seed}).execute()
        self.assertEqual(callback.call_count, 4)

    def test_cost_units_are_part_of_the_cache_identity(self):
        callback = Mock(return_value=S.Observation("e", "x", "x", 3))
        with tempfile.TemporaryDirectory() as d:
            for unit in ("generated_tokens", "microseconds"):
                rt = C.Runtime(Path(d)/"cache.db", context(), cost_unit=unit)
                rt.action("answer", S.Action("a", 100, callback), {}).execute()
        self.assertEqual(callback.call_count, 2)

    def test_budget_refusal_never_queries_cache_or_callback(self):
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            rt.store.get = Mock(side_effect=AssertionError("future evidence was inspected"))
            callback = Mock(side_effect=AssertionError("future callback executed"))
            a = rt.action("answer", S.Action("draw7", 100, callback), {})
            out = S.decide([a], S.Policy("p", 99, min_votes=1))
            self.assertEqual(out.reason, "budget_guard"); rt.store.get.assert_not_called()
            callback.assert_not_called(); self.assertEqual(rt.events, [])

    def test_reused_evidence_cannot_earn_duplicate_votes(self):
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            actions = [rt.action("answer", S.Action(str(i), 100,
                    lambda: S.Observation("same-proof", "42", "42", 1)), {"i":i}) for i in range(2)]
            with self.assertRaisesRegex(ValueError, "duplicate evidence"):
                S.decide(actions, S.Policy("p", 1000, min_votes=2))

    def test_failure_charged_and_not_cached(self):
        callback = Mock(side_effect=RuntimeError("backend failed"))
        with tempfile.TemporaryDirectory() as d:
            for _ in range(2):
                rt = C.Runtime(Path(d)/"cache.db", context())
                action = rt.action("answer", S.Action("a", 100, callback), {})
                out = S.decide([action], S.Policy("p", 100, min_votes=1))
                self.assertEqual(out.consumed_cost, 100)
                self.assertEqual(rt.accounting()["new_consumed_cost"], 100)
        self.assertEqual(callback.call_count, 2)

    def test_tampered_observation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            callback = Mock(return_value=S.Observation("e", "x", "x", 1))
            action = rt.action("answer", S.Action("a", 100, callback), {})
            action.execute()
            with sqlite3.connect(rt.store.path) as db:
                db.execute("UPDATE observations SET body=?", (b'{}',))
            with self.assertRaises(C.IntegrityError):
                action.execute()
            callback.assert_called_once()

    def test_cached_wrapper_cannot_hide_an_observed_cost_overrun(self):
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            action = rt.action("answer", S.Action("a", 100,
                lambda: S.Observation("e", "x", "x", 101)), {})
            with self.assertRaises(S.ContractViolation):
                S.decide([action], S.Policy("p", 100, min_votes=1))
            self.assertFalse(rt.accounting()["execution_contract_valid"])
            with sqlite3.connect(rt.store.path) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM observations").fetchone()[0], 0)

    def test_corrupt_cache_aborts_shared_runtime_instead_of_claiming_a_cost_cap(self):
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            action = rt.action("answer", S.Action("a", 100,
                lambda: S.Observation("e", "x", "x", 3)), {})
            action.execute()
            with sqlite3.connect(rt.store.path) as db:
                db.execute("UPDATE observations SET body=?", (b'{}',))
            with self.assertRaises(S.ContractViolation):
                S.decide([action], S.Policy("p", 100, min_votes=1))

    def test_non_roundtripping_answers_cannot_change_between_cold_and_warm(self):
        from dataclasses import dataclass
        @dataclass
        class Answer:
            x: int
        for answer in ((1, 2), {1: "value"}, Answer(1)):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as d:
                rt = C.Runtime(Path(d)/"cache.db", context())
                action = rt.action("answer", S.Action("a", 100,
                    lambda: S.Observation("e", "x", answer, 3)), {})
                with self.assertRaises(S.ContractViolation):
                    S.decide([action], S.Policy("p", 100, min_votes=1))

    def test_rehashed_malformed_cache_cannot_become_an_ordinary_failure(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            rt = C.Runtime(Path(d)/"cache.db", context())
            action = rt.action("answer", S.Action("a", 100,
                lambda: S.Observation("e", "x", "x", 3)), {})
            action.execute()
            raw = b'[]'
            with sqlite3.connect(rt.store.path) as db:
                db.execute("UPDATE observations SET sha=?,body=?", (hashlib.sha256(raw).hexdigest(), raw))
            with self.assertRaises(S.ContractViolation):
                S.decide([action], S.Policy("p", 100, min_votes=1))
            self.assertFalse(rt.accounting()["execution_contract_valid"])

    def test_concurrent_same_action_runs_once(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        callback = Mock(side_effect=lambda: (time.sleep(.02), S.Observation("e", "x", "x", 3))[1])
        with tempfile.TemporaryDirectory() as d:
            store = C.EvidenceStore(Path(d)/"cache.db")
            def run():
                rt = C.Runtime(store, context())
                obs = rt.action("answer", S.Action("a", 100, callback), {}).execute()
                return obs, rt.accounting()
            with ThreadPoolExecutor(max_workers=4) as pool:
                outputs = list(pool.map(lambda _: run(), range(4)))
            self.assertEqual(sum(a["new_consumed_cost"] for _, a in outputs), 3)
            self.assertEqual(sum(a["hits"] for _, a in outputs), 3)
        callback.assert_called_once()


if __name__ == "__main__":
    unittest.main()
