"""Adversarial repair contracts and independent finite relational oracles."""
from collections import Counter
import json
import random
import unittest

import incremental_runtime as I
import incremental_relations as R


def text(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def oracle_bag(rows):
    counts = Counter(text(row) for row in rows)
    return [{"row": json.loads(key), "weight": counts[key]} for key in sorted(counts)]


def runtime(facts, definitions, *, checked=False):
    return I.Runtime(facts, definitions, R.install(I.Registry(), verify_repair=checked))


class RepairTests(unittest.TestCase):
    def test_checked_repair_matches_value_and_complete_trace(self):
        def evaluate(r, p):
            return sum(r.get("numbers"))
        def repair(r, p, old):
            new = r.get("numbers")
            return old.value + sum(new) - sum(old.get("numbers"))
        rt = I.Runtime({"numbers": [2, 3]}, {"n": I.Definition("sum", "1")},
                       I.Registry().register("sum", "1", evaluate, repair=repair))
        self.assertEqual(rt.demand("n").value, 5)
        rt.reset_stats(); rt.update({"numbers": [7, 3]})
        self.assertEqual(rt.demand("n").value, 10)
        self.assertEqual(rt.stats["repair_calls"], 1)
        self.assertEqual(rt.stats["repair_checks"], 1)
        self.assertEqual(rt.stats["evaluator_calls"], 1)
        self.assertEqual(rt.demand("n").to_record(), rt.cold("n").to_record())

    def test_wrong_repair_value_never_publishes(self):
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1")},
            I.Registry().register("read", "1", lambda r, p: r.get("x"),
                repair=lambda r, p, old: (r.get("x"), old.value)[1]))
        self.assertEqual(rt.demand("n").value, 1)
        rt.update({"x": 2})
        for _ in range(2):
            with self.assertRaises(I.RepairMismatch):
                rt.demand("n")
        self.assertEqual(rt.cold("n").value, 2)
        rt.update({"x": 1})
        self.assertEqual(rt.demand("n").value, 1)

    def test_equal_value_with_missing_new_branch_dependency_is_refused(self):
        def bad(r, p, old):
            r.get("which")
            return old.value
        rt = I.Runtime({"which": "a", "a": 1, "b": 1},
            {"n": I.Definition("branch", "1")}, I.Registry().register(
                "branch", "1", lambda r, p: r.get(r.get("which")), repair=bad))
        rt.demand("n"); rt.update({"which": "b"})
        with self.assertRaises(I.RepairMismatch):
            rt.demand("n")

    def test_rebuild_replaces_dynamic_trace(self):
        rt = I.Runtime({"which": "a", "a": 1, "b": 7},
            {"n": I.Definition("branch", "1")}, I.Registry().register(
                "branch", "1", lambda r, p: r.get(r.get("which")),
                repair=lambda r, p, old: I.REBUILD))
        rt.demand("n"); rt.update({"which": "b"})
        result = rt.demand("n")
        self.assertEqual(result.value, 7)
        self.assertEqual([d.key for d in result.dependencies], ["which", "b"])
        self.assertEqual(rt.stats["repair_fallbacks"], 1)
        rt.reset_stats(); rt.update({"a": 99})
        self.assertEqual(rt.demand("n").value, 7)
        self.assertEqual(rt.stats["repair_calls"], 0)

    def test_failed_tracked_read_cannot_hide_inside_repair_or_rebuild(self):
        def evaluate(r, p):
            return r.get("x") + r.get("child")
        def repair(r, p, old):
            r.get("x")
            try:
                r.get("child")
            except ZeroDivisionError:
                pass
            return I.REBUILD
        reg = (I.Registry().register("divide", "1", lambda r, p: 1 / r.get("denom"))
               .register("add", "1", evaluate, repair=repair, verify_repair=False))
        rt = I.Runtime({"x": 2, "denom": 1}, {"child": I.Definition("divide", "1"),
                                               "n": I.Definition("add", "1")}, reg)
        self.assertEqual(rt.demand("n").value, 3)
        rt.update({"x": 3, "denom": 0})
        with self.assertRaises(I.ContractError):
            rt.demand("n")

    def test_previous_evidence_read_preserves_actual_value_and_absence(self):
        seen = []
        def evaluate(r, p):
            return [r.get("x", 9, observe="evidence"), r.exists("x", observe="evidence")]
        def repair(r, p, old):
            seen.append([old.get("x", 9, observe="evidence"), old.exists("x", observe="evidence")])
            return evaluate(r, p)
        rt = I.Runtime({}, {"n": I.Definition("e", "1")},
            I.Registry().register("e", "1", evaluate, repair=repair))
        rt.demand("n"); rt.update({"x": None})
        self.assertEqual(rt.demand("n").value, [None, True])
        rt.update(remove=("x",)); self.assertEqual(rt.demand("n").value, [9, False])
        self.assertEqual(seen, [[9, False], [None, True]])

    def test_prior_values_and_readers_cannot_escape_mutably(self):
        held = []
        def repair(r, p, old):
            held.append((r, old))
            value = old.get("x")
            value.append(100)
            old.value.append(200)
            self.assertEqual(old.get("x"), [1])
            self.assertEqual(old.value, [1])
            with self.assertRaises(I.ContractError):
                old.get("not-read")
            return r.get("x")
        rt = I.Runtime({"x": [1]}, {"n": I.Definition("read", "1")},
            I.Registry().register("read", "1", lambda r, p: r.get("x"), repair=repair))
        rt.demand("n"); rt.update({"x": [2]}); rt.demand("n")
        with self.assertRaises(I.ContractError):
            held[0][0].get("x")
        with self.assertRaises(I.ContractError):
            held[0][0].record_work("late")

    def test_multiple_edits_repair_from_last_successful_evaluation(self):
        seen = []
        def repair(r, p, old):
            seen.append(old.get("x"))
            return old.value + r.get("x") - old.get("x")
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1")},
            I.Registry().register("read", "1", lambda r, p: r.get("x"), repair=repair))
        rt.demand("n"); rt.update({"x": 2}); rt.update({"x": 3}); rt.update({"x": 5})
        self.assertEqual(rt.demand("n").value, 5)
        self.assertEqual(seen, [1])

    def test_fork_copies_prior_observations_restore_is_cold(self):
        def repair(r, p, old):
            return old.value + r.get("x") - old.get("x")
        reg = I.Registry().register("read", "1", lambda r, p: r.get("x"),
                                    repair=repair, verify_repair=False)
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1")}, reg)
        rt.demand("n")
        branch = rt.fork("alternative"); branch.update({"x": 9})
        self.assertEqual(branch.demand("n").value, 9)
        self.assertEqual(branch.stats["repair_calls"], 1)
        self.assertEqual(rt.demand("n").value, 1)
        cold = I.Runtime.restore(branch.export(), reg)
        self.assertEqual(cold.demand("n").to_record(), branch.demand("n").to_record())
        self.assertEqual(cold.stats["repair_calls"], 0)

    def test_implementation_change_skips_old_derivative_and_registry_is_pinned(self):
        def impossible(r, p, old):
            raise AssertionError("old repair must not run for a changed implementation")
        reg = (I.Registry().register("read", "1", lambda r, p: r.get("x"), repair=impossible)
               .register("read", "2", lambda r, p: 2 * r.get("x")))
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1")}, reg)
        reg._repairs.clear()  # Mutating a caller's registry does not mutate its snapshot.
        self.assertIn(("read", "1"), rt._registry._repairs)
        rt.demand("n"); rt.update(definitions={"n": I.Definition("read", "2")})
        self.assertEqual(rt.demand("n").value, 2)

    def test_explicit_trusted_mode_still_needs_its_derivative_law(self):
        # This control demonstrates the trust boundary, not a passing bad algorithm.
        rt = I.Runtime({"x": 1}, {"n": I.Definition("read", "1")}, I.Registry().register(
            "read", "1", lambda r, p: r.get("x"),
            repair=lambda r, p, old: (r.get("x"), old.value)[1], verify_repair=False))
        rt.demand("n"); rt.update({"x": 2})
        self.assertNotEqual(rt.demand("n").value, rt.cold("n").value)

    def test_bad_registration_and_work_counters_refused(self):
        for options in ({"repair": 3}, {"verify_repair": 1}):
            with self.assertRaises(I.ContractError):
                I.Registry().register("x", "1", lambda r, p: 1, **options)
        def evaluate(r, p):
            with self.assertRaises(I.ContractError):
                r.record_work("work", True)
            with self.assertRaises(I.ContractError):
                r.record_work("work", -1)
            return 1
        rt = I.Runtime({}, {"n": I.Definition("x", "1")}, I.Registry().register("x", "1", evaluate))
        self.assertEqual(rt.demand("n").value, 1)


class RelationTests(unittest.TestCase):
    def test_bag_types_multiplicity_and_inverse_batch(self):
        before = R.bag([{"v": 1}, {"v": True}, {"v": 1}, {"v": 1.0}])
        self.assertEqual(len(before), 3)
        after = R.bag([{"v": 1.0}, {"v": 2}])
        self.assertEqual(R.apply_delta(before, R.difference(before, after)), after)
        self.assertEqual(R.apply_delta(after, R.difference(after, before)), before)
        with self.assertRaises(I.ContractError):
            R.apply_delta([], [{"row": {"v": 1}, "weight": -1}])

    def test_invalid_relation_encodings_fail_without_result(self):
        for value in ([{"row": {}, "weight": True}], [{"row": {}, "weight": 0}],
                      [{"row": {}, "weight": -1}], [{"row": [], "weight": 1}],
                      [{"row": {}, "weight": 1}, {"row": {}, "weight": 2}]):
            rt = runtime({"a": value}, {"d": R.definition("distinct", source="a")})
            with self.assertRaises(I.ContractError):
                rt.demand("d")

    def test_projection_map_filter_and_collapsed_duplicates(self):
        first = [{"x": 2, "group": "a"}, {"x": 3, "group": "a"}]
        defs = {"project": R.definition("project", source="a", fields={"g": "group"}),
                "map": R.definition("map", source="a", fields={"square": {
                    "op": "mul", "args": [{"field": "x"}, {"field": "x"}]}}),
                "filter": R.definition("filter", source="a", predicate={
                    "op": "gt", "args": [{"field": "x"}, {"literal": 2}]})}
        rt = runtime({"a": R.bag(first)}, defs, checked=True)
        self.assertEqual(rt.demand("project").value, R.bag([{"g": "a"}, {"g": "a"}]))
        rt.demand("map"); rt.demand("filter")
        rt.update({"a": R.bag([first[0], {"x": 4, "group": "b"}])})
        self.assertEqual(rt.demand("map").value, R.bag([{"square": 4}, {"square": 16}]))
        self.assertEqual(rt.demand("filter").value, R.bag([{"x": 4, "group": "b"}]))
        for node in defs:
            self.assertEqual(rt.demand(node).to_record(), rt.cold(node).to_record())

    def test_join_simultaneous_insertions_retractions_and_multiplicity_cross_term(self):
        left, right = {"key": 1, "l": "a"}, {"key": 1, "r": "b"}
        rt = runtime({"a": R.bag([left]), "b": R.bag([right])},
            {"j": R.definition("join", left="a", right="b", left_on=["key"], right_on=["key"])}, checked=True)
        rt.demand("j")
        rt.update({"a": R.bag([left] * 2), "b": R.bag([right] * 3)})
        self.assertEqual(rt.demand("j").value, [{"row": {"left": left, "right": right}, "weight": 6}])
        rt.update({"a": [], "b": []}); self.assertEqual(rt.demand("j").value, [])
        rt.update({"a": R.bag([left]), "b": R.bag([right])})
        self.assertEqual(rt.demand("j").value, R.bag([{"left": left, "right": right}]))

    def test_self_join_uses_cross_term_once(self):
        rt = runtime({"a": R.bag([{"k": 1}])},
            {"j": R.definition("join", left="a", right="a", left_on=["k"], right_on=["k"])}, checked=True)
        rt.demand("j"); rt.update({"a": R.bag([{"k": 1}] * 3)})
        self.assertEqual(rt.demand("j").value[0]["weight"], 9)

    def test_group_deletion_negative_fields_and_empty_groups(self):
        rows = [{"g": "a", "v": -3}, {"g": "a", "v": 7}, {"g": "b", "v": 0}]
        rt = runtime({"a": R.bag(rows)}, {"g": R.definition("group", source="a",
            keys={"group": "g"}, sums={"total": "v"})}, checked=True)
        self.assertEqual(rt.demand("g").value, R.bag([
            {"group": {"group": "a"}, "count": 2, "sums": {"total": 4}},
            {"group": {"group": "b"}, "count": 1, "sums": {"total": 0}}]))
        rt.update({"a": R.bag([rows[2]])})
        self.assertEqual(rt.demand("g").value, R.bag([
            {"group": {"group": "b"}, "count": 1, "sums": {"total": 0}}]))
        rt.update({"a": []}); self.assertEqual(rt.demand("g").value, [])

    def test_anti_join_reacts_only_to_zero_crossing_and_left_changes(self):
        left = [{"k": 1, "v": "a"}, {"k": 1, "v": "b"}, {"k": 2, "v": "c"}]
        rt = runtime({"a": R.bag(left), "b": []}, {"n": R.definition("anti", left="a", right="b",
            left_on=["k"], right_on=["k"])})
        self.assertEqual(rt.demand("n").value, R.bag(left))
        rt.update({"b": R.bag([{"k": 1}])})
        self.assertEqual(rt.demand("n").value, R.bag([left[2]]))
        rt.reset_stats(); rt.update({"b": R.bag([{"k": 1}] * 3)})
        self.assertEqual(rt.demand("n").value, R.bag([left[2]]))
        self.assertEqual(rt.stats["operator_work"].get("anti_rows", 0), 0)
        rt.update({"b": [], "a": R.bag([left[1], left[2], {"k": 3, "v": "d"}])})
        self.assertEqual(rt.demand("n").to_record(), rt.cold("n").to_record())

    def test_distinct_handles_duplicate_removal_and_union_repeated_sources(self):
        rt = runtime({"a": R.bag([{"x": 1}] * 2), "b": []}, {
            "u": R.definition("union", sources=["a", "a", "b"]),
            "d": R.definition("distinct", source="u")}, checked=True)
        self.assertEqual(rt.demand("u").value[0]["weight"], 4)
        rt.demand("d"); rt.update({"a": R.bag([{"x": 1}])})
        self.assertEqual(rt.demand("d").value, R.bag([{"x": 1}]))
        rt.update({"a": [], "b": R.bag([{"x": 2}])})
        self.assertEqual(rt.demand("d").value, R.bag([{"x": 2}]))

    def test_topk_retains_excluded_rows_and_promotes_after_deletion(self):
        rows = [{"id": "a", "score": 4}, {"id": "b", "score": 7}, {"id": "c", "score": 7}]
        defs = R.topk_definitions("top", "a", order=[{"field": "score", "direction": "desc"}], limit=1)
        rt = runtime({"a": R.bag(rows)}, defs, checked=True)
        self.assertEqual(rt.demand("top").value, R.bag([rows[1]]))
        self.assertEqual(len(rt.demand("top/~arrangement").value["entries"]), 3)
        rt.update({"a": R.bag([rows[0], rows[2]])})
        self.assertEqual(rt.demand("top").value, R.bag([rows[2]]))
        rt.update({"a": R.bag([rows[0], {"id": "d", "score": 9}])})
        self.assertEqual(rt.demand("top").value, R.bag([{"id": "d", "score": 9}]))
        self.assertEqual(rt.demand("top").to_record(), rt.cold("top").to_record())

    def test_topk_counts_duplicates_and_limit_only_reuses_arrangement(self):
        rt = runtime({"a": R.bag([{"v": 1}] * 3 + [{"v": 2}]), "k": 2},
            R.topk_definitions("top", "a", order=[{"field": "v", "direction": "asc"}], limit_key="k"))
        self.assertEqual(rt.demand("top").value, [{"row": {"v": 1}, "weight": 2}])
        rt.reset_stats(); rt.update({"k": 4})
        self.assertEqual(rt.demand("top").value, R.bag([{"v": 1}] * 3 + [{"v": 2}]))
        self.assertEqual(rt.stats["repair_calls"], 0)
        self.assertEqual(rt.stats["by_node"], {"top": 1})
        rt.update({"k": 0}); self.assertEqual(rt.demand("top").value, [])

    def test_equal_source_reassertion_renews_evidence_without_derivative(self):
        source = R.bag([{"g": 1, "v": 3}])
        rt = runtime({"a": source}, {"g": R.definition("group", source="a", keys={}, sums={"v": "v"})})
        before = rt.demand("g")
        rt.reset_stats(); rt.update({"a": source}); after = rt.demand("g")
        self.assertEqual(before.value, after.value)
        self.assertNotEqual(before.evidence_identity, after.evidence_identity)
        self.assertEqual(rt.stats["repair_calls"], 0)
        self.assertEqual(after.to_record(), rt.cold("g").to_record())

    def test_bad_changed_field_does_not_replace_old_materialization(self):
        rt = runtime({"a": R.bag([{"v": 3}])},
            {"g": R.definition("group", source="a", keys={}, sums={"v": "v"})})
        rt.demand("g"); rt.update({"a": R.bag([{"v": True}])})
        with self.assertRaises(I.ContractError):
            rt.demand("g")
        rt.update({"a": R.bag([{"v": 5}])})
        self.assertEqual(rt.demand("g").value,
                         R.bag([{"group": {}, "count": 1, "sums": {"v": 5}}]))

    def test_singleton_sort_validates_type_and_mixed_types_refused(self):
        defs = R.topk_definitions("t", "a", order=[{"field": "v", "direction": "asc"}], limit=1)
        for rows in ([{"v": True}], [{"v": []}], [{"v": 1}, {"v": "1"}]):
            with self.assertRaises(I.ContractError):
                runtime({"a": R.bag(rows)}, defs).demand("t")

    def test_empty_data_does_not_hide_invalid_expression_or_key_schema(self):
        definitions = [R.definition("project", source="a", fields={"x": []}),
            R.definition("map", source="a", fields={"x": {"op": "unknown", "args": []}}),
            R.definition("filter", source="a", predicate={"field": []}),
            R.definition("join", left="a", right="a", left_on=[[]], right_on=["x"]),
            R.definition("group", source="a", keys={}, sums={"x": []})]
        for definition in definitions:
            with self.assertRaises(I.ContractError):
                runtime({"a": []}, {"n": definition}).demand("n")

    def test_take_checks_supplied_arrangement_before_claiming_topk(self):
        forged = {"schema": R.ORDER_SCHEMA,
            "order": [{"field": "v", "direction": "desc"}],
            "entries": [{"row": {"v": 1}, "weight": 1}, {"row": {"v": 9}, "weight": 1}]}
        with self.assertRaises(I.ContractError):
            runtime({"a": forged}, {"n": R.definition("take", source="a", limit=1)}).demand("n")

    def test_sparse_join_group_and_order_do_less_operator_work(self):
        left = [{"k": 0, "id": i, "v": i} for i in range(32)]
        right = [{"k": 0, "id": i} for i in range(24)]
        defs = {"join": R.definition("join", left="a", right="b", left_on=["k"], right_on=["k"]),
                "group": R.definition("group", source="join", keys={}, sums={"v": ["left", "v"]})}
        defs.update(R.topk_definitions("top", "a", order=[{"field": "v", "direction": "desc"}], limit=3))
        rt = runtime({"a": R.bag(left), "b": R.bag(right)}, defs)
        rt.demand("group"); rt.demand("top")
        rt.reset_stats(); rt.update({"a": R.bag(left + [{"k": 0, "id": 99, "v": 100}])})
        inc_group, inc_top = rt.demand("group"), rt.demand("top")
        work = rt.stats["operator_work"]
        cold = rt.cold_runtime()
        self.assertEqual(inc_group.to_record(), cold.demand("group").to_record())
        self.assertEqual(inc_top.to_record(), cold.demand("top").to_record())
        self.assertEqual(work["join_pairs"], 24)
        self.assertEqual(work["group_rows"], 24)
        self.assertEqual(cold.stats["operator_work"]["join_pairs"], 33 * 24)
        self.assertEqual(cold.stats["operator_work"]["group_rows"], 33 * 24)
        self.assertLess(work["order_comparisons"], cold.stats["operator_work"]["order_comparisons"])
        self.assertEqual(rt.stats["repair_checks"], 0)

    def test_400_generated_updates_match_independent_expanded_row_oracle(self):
        rng = random.Random(601122)
        left_rows = [{"id": i, "key": i % 3, "v": i - 2} for i in range(6)]
        right_rows = [{"id": i, "key": i % 3} for i in range(5)]
        a, b, limit = [0] * 6, [0] * 5, 3
        defs = {"join": R.definition("join", left="a", right="b", left_on=["key"], right_on=["key"]),
                "anti": R.definition("anti", left="a", right="b", left_on=["key"], right_on=["key"]),
                "group": R.definition("group", source="join", keys={"key": ["left", "key"]},
                                      sums={"total": ["left", "v"]}),
                "distinct": R.definition("distinct", source="a"),
                "project": R.definition("project", source="a", fields={"key": "key"})}
        defs.update(R.topk_definitions("top", "a", order=[{"field": "v", "direction": "desc"}], limit_key="k"))
        rt = runtime({"a": [], "b": [], "k": limit}, defs)
        for node in ("join", "anti", "group", "distinct", "project", "top"):
            rt.demand(node)
        for step in range(400):
            for _ in range(rng.randint(1, 4)):
                counts = a if rng.randrange(2) else b
                counts[rng.randrange(len(counts))] = rng.randrange(4)
            limit = rng.randrange(9)
            left = [row for row, count in zip(left_rows, a) for _ in range(count)]
            right = [row for row, count in zip(right_rows, b) for _ in range(count)]
            rt.update({"a": oracle_bag(left), "b": oracle_bag(right), "k": limit})
            joined = [{"left": x, "right": y} for x in left for y in right if x["key"] == y["key"]]
            groups = {}
            for item in joined:
                key = item["left"]["key"]
                count, total = groups.get(key, (0, 0))
                groups[key] = (count + 1, total + item["left"]["v"])
            expected = {"join": oracle_bag(joined),
                "anti": oracle_bag([x for x in left if not any(y["key"] == x["key"] for y in right)]),
                "group": oracle_bag([{"group": {"key": key}, "count": value[0],
                                      "sums": {"total": value[1]}} for key, value in groups.items()]),
                "distinct": oracle_bag([row for row, count in zip(left_rows, a) if count]),
                "project": oracle_bag([{"key": row["key"]} for row in left]),
                "top": oracle_bag(sorted(left, key=lambda row: (-row["v"], text(row)))[:limit])}
            for node, result in expected.items():
                actual = rt.demand(node)
                self.assertEqual(actual.value, result, (step, node))
                self.assertEqual(actual.to_record(), rt.cold(node).to_record(), (step, node, "cold"))


if __name__ == "__main__":
    unittest.main()
