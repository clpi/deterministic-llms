import copy
from collections import Counter
import json
import random
import unittest

import executable_relations as G
import incremental_runtime as R


def bag(rows):
    counts = Counter(R.canonical(row) for row in rows)
    return [{"row": json.loads(row), "weight": counts[row]} for row in sorted(counts)]


def source(name):
    return {"input": name}


def node(name):
    return {"node": name}


def field(name):
    return {"field": name}


def literal(value):
    return {"literal": value}


def expression(op, *args):
    return {"op": op, "args": list(args)}


def program(nodes, **metrics):
    return {"kind": "relations", "nodes": nodes, "metrics": metrics or {"result": node(next(reversed(nodes)))}}


def runtime(p, values, *, verify_repair=True, namespace="query"):
    bindings = {key: "source/" + key for key in values}
    lowered = G.lower(p, bindings, namespace)
    rt = R.Runtime({bindings[key]: value for key, value in values.items()}, lowered["definitions"],
                   G.install(R.Registry(), verify_repair=verify_repair), scope="relation-program-test")
    return rt, lowered


def pipeline():
    return program({
        "eligible": {"op": "filter", "source": source("orders"),
                     "predicate": expression("gt", field("amount"), literal(5))},
        "joined": {"op": "join", "left": node("eligible"), "right": source("customers"),
                   "left_on": ["customer"], "right_on": ["id"]},
        "totals": {"op": "group", "source": node("joined"),
                   "keys": {"region": ["right", "region"]}, "sums": {"amount": ["left", "amount"]}},
        "missing": {"op": "anti", "left": source("orders"), "right": source("customers"),
                    "left_on": ["customer"], "right_on": ["id"]},
        "unique": {"op": "distinct", "source": source("orders")},
        "ranked": {"op": "arrange", "source": node("unique"),
                   "order": [{"field": "amount", "direction": "desc"}]},
        "top": {"op": "take", "source": node("ranked"), "limit": 2},
    }, totals=node("totals"), missing=node("missing"), top=node("top"))


def reference(orders, customers):
    groups = {}
    for order in orders:
        if order["amount"] <= 5:
            continue
        for customer in customers:
            if order["customer"] == customer["id"]:
                value = groups.setdefault(customer["region"], [0, 0])
                value[0] += 1
                value[1] += order["amount"]
    totals = [{"group": {"region": key}, "count": count, "sums": {"amount": amount}}
              for key, (count, amount) in groups.items()]
    ids = {row["id"] for row in customers}
    missing = [row for row in orders if row["customer"] not in ids]
    unique = {R.canonical(row): row for row in orders}
    selected = sorted(unique.values(), key=lambda row: (-row["amount"], R.canonical(row)))[:2]
    return {"totals": bag(totals), "missing": bag(missing), "top": bag(selected)}


class RelationalPrograms(unittest.TestCase):
    def test_public_operator_examples_have_exact_executable_schemas(self):
        guide = G.PROGRAM_GUIDE
        self.assertEqual(set(guide["root_required_fields"]), {"kind", "nodes", "metrics"})
        self.assertEqual(set(guide["operations"]), G.OPERATIONS)
        values = {"rows": bag([{"id": "a", "value": 3, "bucket": "x", "meta": {"tag": "blue"}}]),
                  "lookup": bag([{"ref_id": "a", "value": 7}]), "more_rows": [], "limit": 1}
        for op, description in guide["operations"].items():
            with self.subTest(op=op):
                example = copy.deepcopy(description["example"])
                self.assertEqual(example["op"], op)
                self.assertEqual(set(example), set(description["required_fields"]))
                nodes = {"example": example}
                if op == "take":
                    nodes["ordered"] = copy.deepcopy(guide["operations"]["arrange"]["example"])
                plan = program(nodes, result=node("example"))
                self.assertEqual(G.validated_program(plan, values, ["result"]), plan)
                rt, lowered = runtime(plan, values)
                self.assertEqual(rt.demand(lowered["root"]).value["status"], "eligible")
                if op == "take":
                    example.pop("limit")
                    example["limit_key"] = source("limit")
                    self.assertEqual(set(example), set(description["alternative_required_fields"]))
                    G.validated_program(program(nodes, result=node("example")), values, ["result"])

    def test_public_shape_examples_preserve_nested_paths_and_weighted_counts(self):
        guide = G.PROGRAM_GUIDE
        a = {"id": "a", "value": 4, "bucket": "blue", "meta": {"tag": "x"}}
        b = {"id": "b", "value": -1, "bucket": "red", "meta": {"tag": "y"}}
        values = {"rows": bag([a, a, b]), "lookup": bag([{"ref_id": "a", "value": 3}])}
        nodes = {"joined": copy.deepcopy(guide["operations"]["join"]["example"]),
                 "grouped": copy.deepcopy(guide["operations"]["group"]["example"]),
                 "missing": copy.deepcopy(guide["operations"]["anti"]["example"]),
                 "mapped": copy.deepcopy(guide["operations"]["map"]["example"]),
                 "join_columns": copy.deepcopy(guide["projection_snippets"]["after_join"]),
                 "group_columns": copy.deepcopy(guide["projection_snippets"]["after_group"])}
        plan = program(nodes, joined=node("join_columns"), grouped=node("group_columns"),
                       missing=node("missing"), mapped=node("mapped"))
        rt, lowered = runtime(plan, values)
        value = rt.demand(lowered["root"]).value
        self.assertEqual(value["status"], "eligible")
        self.assertEqual(value["metrics"], {
            "joined": bag([{"id": "a", "linked_value": 3}, {"id": "a", "linked_value": 3}]),
            "grouped": bag([{"bucket": "blue", "n": 2, "total": 8},
                            {"bucket": "red", "n": 1, "total": -1}]),
            "missing": bag([b]),
            "mapped": bag([{"id": "a", "doubled": 8}, {"id": "a", "doubled": 8},
                           {"id": "b", "doubled": -2}]),
        })

    def test_composed_plan_matches_independent_loop_reference(self):
        orders = [{"customer": 1, "amount": 7}, {"customer": 1, "amount": 7},
                  {"customer": 2, "amount": 4}, {"customer": 3, "amount": 9}]
        customers = [{"id": 1, "region": "west"}, {"id": 1, "region": "west"},
                     {"id": 2, "region": "east"}]
        rt, lowered = runtime(pipeline(), {"orders": bag(orders), "customers": bag(customers)})
        result = rt.demand(lowered["root"]).value
        self.assertEqual(result, {"status": "eligible", "metrics": reference(orders, customers), "reasons": []})

    def test_changing_both_join_sides_preserves_cold_receipts_and_independent_results(self):
        rng = random.Random(6207)
        rt, lowered = runtime(pipeline(), {"orders": [], "customers": []}, verify_repair=False)
        rt.demand(lowered["root"])
        for _ in range(45):
            orders = [{"customer": rng.randrange(4), "amount": rng.randrange(12)} for _ in range(rng.randrange(9))]
            customers = [{"id": rng.randrange(4), "region": rng.choice(["east", "west"])}
                         for _ in range(rng.randrange(7))]
            rt.update({"source/orders": bag(orders), "source/customers": bag(customers)})
            receipt = rt.demand(lowered["root"])
            self.assertEqual(receipt.value["status"], "eligible")
            self.assertEqual(receipt.value["metrics"], reference(orders, customers))
            self.assertEqual(receipt.to_record(), rt.cold_runtime().demand(lowered["root"]).to_record())
        self.assertGreater(rt.stats["repair_calls"], 0)

    def test_map_project_union_nested_paths_and_exact_json_data(self):
        p = program({
            "mapped": {"op": "map", "source": source("rows"), "fields": {
                "name": field(["record", "name"]), "cost": expression("mul", field("price"), field("count")),
                "metadata": field("metadata")}},
            "projected": {"op": "project", "source": node("mapped"), "fields": {"label": "name", "cost": "cost"}},
            "all": {"op": "union", "sources": [node("projected"), node("projected")]},
        }, result=node("all"), raw=node("mapped"))
        rows = [{"record": {"name": "A"}, "price": 7, "count": 3,
                 "metadata": {"float_as_data": 1.5, "missing": None, "tags": [True, "x"]}}]
        rt, lowered = runtime(p, {"rows": bag(rows)})
        result = rt.demand(lowered["root"]).value
        self.assertEqual(result["metrics"]["result"], bag([{"label": "A", "cost": 21}] * 2))
        self.assertEqual(result["metrics"]["raw"][0]["row"]["metadata"], rows[0]["metadata"])

    def test_dynamic_limit_counts_multiplicities_and_order_ties(self):
        p = program({
            "ranked": {"op": "arrange", "source": source("rows"),
                       "order": [{"field": "score", "direction": "desc"}]},
            "top": {"op": "take", "source": node("ranked"), "limit_key": source("limit")},
        })
        a, b = {"id": "a", "score": 7}, {"id": "b", "score": 7}
        rt, lowered = runtime(p, {"rows": bag([b, a, a]), "limit": 2})
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"], bag([a, a]))
        rt.update({"source/limit": 3})
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"], bag([a, a, b]))
        self.assertEqual(rt.demand(lowered["root"]).to_record(), rt.cold_runtime().demand(lowered["root"]).to_record())

    def test_unknown_source_restoration_and_removal_are_tracked(self):
        p = program({"d": {"op": "distinct", "source": source("rows")}})
        rt, lowered = runtime(p, {"rows": None})
        self.assertEqual(rt.demand(lowered["root"]).value["status"], "unknown")
        rt.update({"source/rows": bag([{"id": 1}])})
        self.assertEqual(rt.demand(lowered["root"]).value["status"], "eligible")
        rt.update(remove=["source/rows"])
        self.assertEqual(rt.demand(lowered["root"]).value["status"], "unknown")
        rt.update({"source/rows": []})
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"], [])

    def test_unreachable_missing_input_is_not_read(self):
        p = program({"dead": {"op": "distinct", "source": source("absent")}}, result=source("rows"))
        rt, lowered = runtime(p, {"rows": bag([{"id": 1}]), "absent": None})
        before = rt.demand(lowered["root"])
        rt.update({"source/absent": bag([{"id": 2}]), "unrelated": 3})
        after = rt.demand(lowered["root"])
        self.assertEqual(before.evidence_identity, after.evidence_identity)
        self.assertEqual(rt.stats["evaluator_calls"], 1)

    def test_unrelated_edit_does_not_invalidate_active_plan(self):
        rt, lowered = runtime(pipeline(), {"orders": [], "customers": []})
        before = rt.demand(lowered["root"])
        rt.reset_stats()
        rt.update({"irrelevant": {"id": 1}})
        after = rt.demand(lowered["root"])
        self.assertEqual(before.evidence_identity, after.evidence_identity)
        self.assertEqual(rt.stats["evaluator_calls"], 0)

    def test_existing_delta_repair_is_used_without_reimplementing_transforms(self):
        p = program({"p": {"op": "project", "source": source("rows"), "fields": {"id": "id"}}})
        rt, lowered = runtime(p, {"rows": bag([{"id": i} for i in range(64)])}, verify_repair=False)
        rt.demand(lowered["root"])
        rt.reset_stats()
        rt.update({"source/rows": bag([{"id": i} for i in range(65)])})
        actual = rt.demand(lowered["root"])
        cold = rt.cold_runtime()
        expected = cold.demand(lowered["root"])
        self.assertEqual(actual.to_record(), expected.to_record())
        self.assertEqual(rt.stats["operator_work"]["linear_rows"], 1)
        self.assertEqual(cold.stats["operator_work"]["linear_rows"], 65)

    def test_invalid_dead_operation_expression_and_cycle_are_refused(self):
        bad = [
            program({"d": {"op": "system.exec", "source": source("rows")}}, result=source("rows")),
            program({"d": {"op": "filter", "source": source("rows"),
                            "predicate": {"op": "python", "args": []}}}, result=source("rows")),
            program({"a": {"op": "distinct", "source": node("b")},
                     "b": {"op": "distinct", "source": node("a")}}, result=source("rows")),
        ]
        for p in bad:
            with self.subTest(program=p), self.assertRaises(R.ContractError):
                G.validated_program(p, {"rows"})

    def test_physical_keys_undeclared_refs_and_output_mismatch_are_refused(self):
        p = program({"d": {"op": "distinct", "source": source("rows")}})
        for ref in ["secret/rows", source("secret/rows"), node("absent"), {"input": "rows", "node": "d"}]:
            q = copy.deepcopy(p)
            q["nodes"]["d"]["source"] = ref
            with self.subTest(ref=ref), self.assertRaises(R.ContractError):
                G.validated_program(q, {"rows"})
        with self.assertRaisesRegex(R.ContractError, "outputs"):
            G.validated_program(p, {"rows"}, ["different"])

    def test_reference_alias_and_fingerprint_definitions(self):
        p = program({"a": {"op": "distinct", "source": source("rows")},
                     "b": {"op": "distinct", "source": source("rows")}}, first=node("a"), second=node("b"))
        lowered = G.lower(p, {"rows": "data"}, "query")
        self.assertEqual(len(lowered["definitions"]), 2)
        self.assertEqual(lowered["implementation"], G.IMPLEMENTATION)
        with self.assertRaisesRegex(R.ContractError, "aliases"):
            G.lower(p, {"rows": "query/root"}, "query")

    def test_internal_definition_substitution_is_refused_even_for_equal_values(self):
        p = program({"d": {"op": "distinct", "source": source("rows")}})
        lowered = G.lower(p, {"rows": "data"}, "query")
        registry = G.install(R.Registry())
        registry.register("test.same-value", "1", lambda reader, params: params)
        rt = R.Runtime({"data": bag([{"id": 1}])}, lowered["definitions"], registry)
        self.assertEqual(rt.demand(lowered["root"]).value["status"], "eligible")
        key = next(k for k in lowered["definitions"] if k != lowered["root"])
        old = rt.demand(key).value
        rt.update(definitions={key: R.Definition("test.same-value", "1", old)})
        result = rt.demand(lowered["root"]).value
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("relation-definition-changed", result["reasons"])

    def test_malformed_current_data_is_explicit_refusal_not_failed_read(self):
        p = program({"p": {"op": "project", "source": source("rows"), "fields": {"id": "id"}}})
        for data in ["not a bag", [{"row": {}, "weight": 0}], bag([{"missing": 1}])]:
            with self.subTest(data=data):
                rt, lowered = runtime(p, {"rows": data})
                result = rt.demand(lowered["root"])
                self.assertEqual(result.value["status"], "ineligible")
                self.assertEqual(result.to_record(), rt.cold_runtime().demand(lowered["root"]).to_record())

    def test_join_bounds_refuse_explosion_but_admit_sparse_large_inputs(self):
        p = program({"j": {"op": "join", "left": source("a"), "right": source("b"),
                           "left_on": ["key"], "right_on": ["key"]}})
        rt, lowered = runtime(p, {"a": bag([{"key": 0, "id": i} for i in range(65)]),
                                  "b": bag([{"key": 0, "id": i} for i in range(65)])})
        self.assertEqual(rt.demand(lowered["root"]).value["status"], "ineligible")
        rt.update({"source/a": bag([{"key": i} for i in range(100)]),
                   "source/b": bag([{"key": i} for i in range(100)])})
        result = rt.demand(lowered["root"]).value
        self.assertEqual(result["status"], "eligible")
        self.assertEqual(len(result["metrics"]["result"]), 100)

    def test_arithmetic_bound_refuses_before_large_integer_evaluation(self):
        value = literal(1 << (E_BITS := 4095))
        for _ in range(16):
            value = expression("mul", value, literal(1 << E_BITS))
        p = program({"m": {"op": "map", "source": source("rows"), "fields": {"n": value}}})
        rt, lowered = runtime(p, {"rows": bag([{}])})
        result = rt.demand(lowered["root"]).value
        self.assertEqual(result["status"], "ineligible")
        self.assertIn("operation bit limit", result["reasons"][0])

    def test_program_and_expression_size_envelopes_are_checked(self):
        nodes = {str(i): {"op": "distinct", "source": source("rows")} for i in range(G.MAX_NODES + 1)}
        with self.assertRaisesRegex(R.ContractError, "bounded"):
            G.validated_program(program(nodes), {"rows"})
        p = program({"d": {"op": "distinct", "source": source("rows")}})
        p["extra"] = None
        with self.assertRaises(R.ContractError):
            G.validated_program(p, {"rows"})
        cycle = []
        cycle.append(cycle)
        with self.assertRaises(R.ContractError):
            G.validated_program(cycle, {"rows"})

    def test_empty_union_is_legal_but_unreachable_malformed_fields_are_not(self):
        p = program({"empty": {"op": "union", "sources": []}})
        rt, lowered = runtime(p, {})
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"], [])
        p["nodes"]["bad"] = {"op": "project", "source": node("empty"), "fields": {"x": []}}
        with self.assertRaises(R.ContractError):
            G.validated_program(p, {})

    def test_program_and_bindings_are_defensive(self):
        p = program({"d": {"op": "distinct", "source": source("rows")}})
        bindings = {"rows": "data"}
        lowered = G.lower(p, bindings, "query")
        p["nodes"]["d"]["source"] = source("other")
        bindings["rows"] = "secret"
        rt = R.Runtime({"data": bag([{"id": 1}])}, lowered["definitions"], G.install(R.Registry()))
        self.assertEqual(rt.demand(lowered["root"]).value["metrics"]["result"], bag([{"id": 1}]))


if __name__ == "__main__":
    unittest.main()
